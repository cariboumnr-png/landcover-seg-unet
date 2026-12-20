# =========================================================================== #
#            Copyright © His Majesty the King in right of Ontario,            #
#         as represented by the Minister of Natural Resources, 2026.          #
#                                                                             #
#                      © King's Printer for Ontario, 2026.                    #
#                                                                             #
#       Licensed under the Apache License, Version 2.0 (the 'License');       #
#          you may not use this file except in compliance with the            #
#                                  License.                                   #
#                  You may obtain a copy of the License at:                   #
#                                                                             #
#                  http://www.apache.org/licenses/LICENSE-2.0                 #
#                                                                             #
#    Unless required by applicable law or agreed to in writing, software      #
#     distributed under the License is distributed on an 'AS IS' BASIS,       #
#      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        #
#                                   implied.                                  #
#       See the License for the specific language governing permissions       #
#                       and limitations under the License.                    #
# =========================================================================== #

'''
MLflow pyfunc wrapper and signature helpers for MultiHeadUNet models.

Serializes minimal JSON-compatible model construction metadata alongside
saved checkpoints so inference containers can reconstruct and evaluate
`MultiHeadUNet` without access to raw or prepared datasets.

Public APIs:
    - `LandsegPyfuncModel`: MLflow PythonModel inference wrapper.
    - `MODEL_META_SCHEMA_ID`: Schema ID for bundled model metadata.
    - `build_model_meta`: Build JSON model metadata.
    - `build_model_signature_and_example`: Build MLflow signature.
    - `load_pyfunc_inference_bundle`: Load model and meta from URI.
'''

# standard imports
import collections.abc
import json
import pathlib
import typing
# third-party imports
import mlflow.models
import mlflow.pyfunc
import mlflow.pyfunc.model as pyfunc_model
import mlflow.types
import numpy
import omegaconf
import pandas
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.geopipe as geopipe
import landseg.models as models
import landseg.runtime as runtime


# ----- public constants
MODEL_META_SCHEMA_ID = 'pyfunc_model_meta/v0.2.0'
_SUPPORTED_META_SCHEMA_IDS = frozenset({
    'pyfunc_model_meta/v0.1.0',
    MODEL_META_SCHEMA_ID,
})


# ----- public classes
# pylint: disable-next=abstract-method
class LandsegPyfuncModel(pyfunc_model.PythonModel):
    '''
    MLflow `PythonModel` serving wrapper for `MultiHeadUNet`.

    Reconstructs the PyTorch model purely from bundled `model_meta` JSON
    and checkpoint artifacts inside `load_context`, avoiding any runtime
    dependency on `prepared_data`.
    '''

    def __init__(self, device: str | None = None) -> None:
        '''
        Initialize wrapper with optional inference device override.

        Args:
            device:
                Target device (`'cpu'`, `'cuda'`, `'auto'`, or `None` to
                select `'cuda'` when available and `'cpu'` otherwise).
        '''
        self._device_preference = device
        self._device = 'cpu'
        self._model: core.MultiheadModelLike | None = None
        self._model_meta: dict[str, typing.Any] | None = None

    @property
    def model(self) -> core.MultiheadModelLike | None:
        '''Return the loaded PyTorch multi-head model, if initialized.'''
        return self._model

    @property
    def model_meta(self) -> dict[str, typing.Any] | None:
        '''Return loaded `model_meta` payload, if initialized.'''
        return self._model_meta

    def load_context(
        self,
        context: pyfunc_model.PythonModelContext,
    ) -> None:
        '''
        Reconstruct `MultiHeadUNet` and load bundled checkpoint weights.

        Args:
            context:
                MLflow context exposing `'model_meta'` and
                `'checkpoint'` artifact paths.

        Raises:
            KeyError:
                If `'model_meta'` or `'checkpoint'` artifact is missing.
            FileNotFoundError:
                If either artifact path does not exist on disk.
        '''
        if 'model_meta' not in context.artifacts:
            raise KeyError("Required artifact 'model_meta' missing")
        if 'checkpoint' not in context.artifacts:
            raise KeyError("Required artifact 'checkpoint' missing")

        meta_fpath = pathlib.Path(context.artifacts['model_meta'])
        ckpt_fpath = pathlib.Path(context.artifacts['checkpoint'])
        if not meta_fpath.is_file():
            raise FileNotFoundError(
                f'Bundled model_meta artifact not found: {meta_fpath}'
            )
        if not ckpt_fpath.is_file():
            raise FileNotFoundError(
                f'Bundled checkpoint artifact not found: {ckpt_fpath}'
            )

        meta = json.loads(meta_fpath.read_text(encoding='utf-8'))
        _validate_model_meta(meta)

        device = runtime.resolve_device(self._device_preference or 'auto')
        dataspecs = _dataspecs_from_meta(meta)
        models_cfg = _models_config_from_dict(meta['models'])

        model = models.build_multihead_unet(
            patch_size=int(meta['patch_size']),
            dataspecs=dataspecs,
            unet_backbone_config=models_cfg.unet_backbone_config,
            conditioning_config=models_cfg.conditioning_config,
            device=device,
            enable_clamp=models_cfg.numeric_safety.enable_clamp,
            clamp_range=tuple(models_cfg.numeric_safety.clamp_range),
        )
        model.to(device)
        artifacts.load_checkpoint(
            model=model,
            fpath=ckpt_fpath,
            map_device=device,
        )
        model.eval()

        self._device = device
        self._model = model
        self._model_meta = meta

    def predict(  # type: ignore[override]
        self,
        context,
        model_input,
        params=None,
    ):
        '''
        Run inference on patch arrays and return per-head numpy logits.

        Args:
            context:
                MLflow PythonModel context (lazy-loads if unloaded).
            model_input:
                Batch input as a 4D `numpy.ndarray` `(B, C, H, W)`, a
                mapping with `'image'` (and optional domain tensors),
                or a `pandas.DataFrame` with an `'image'` column.
            params:
                Optional unused MLflow runtime inference parameters.

        Returns:
            dict[str, numpy.ndarray]:
                Mapping from prediction head names to float32 logit
                arrays of shape `(B, num_classes, H, W)`.
        '''
        del params
        if self._model is None:
            if context is None:
                raise RuntimeError(
                    'Model is not loaded; call load_context() first.'
                )
            self.load_context(context)
        assert self._model is not None

        x_arr, ids_arr, vec_arr = _coerce_model_inputs(model_input)
        x_tensor = torch.as_tensor(
            x_arr,
            dtype=torch.float32,
            device=self._device,
        )
        ids_tensor = (
            torch.as_tensor(ids_arr, dtype=torch.long, device=self._device)
            if ids_arr is not None
            else None
        )
        vec_tensor = (
            torch.as_tensor(
                vec_arr,
                dtype=torch.float32,
                device=self._device,
            )
            if vec_arr is not None
            else None
        )

        with torch.inference_mode():
            outputs = self._model(
                x_tensor,
                ids_domain=ids_tensor,
                vec_domain=vec_tensor,
            )
        return {
            head: tensor.detach().cpu().numpy().astype(
                numpy.float32,
                copy=False,
            )
            for head, tensor in outputs.items()
        }


# ----- public functions
def build_model_meta(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    config: typing.Mapping[str, typing.Any],
    dataspecs: core.DataSpecs | None = None,
    prepared_schema: typing.Mapping[str, typing.Any] | None = None,
    head_counts: typing.Mapping[str, int] | None = None,
    band_map: typing.Mapping[str, int] | None = None,
    height_width: int | None = None,
    domain_ids_num: int = 0,
    domain_vec_dim: int = 0,
    image_stats: (
        typing.Mapping[str, typing.Mapping[str, typing.Any]] | None
    ) = None,
    class_names: typing.Mapping[str, typing.Any] | None = None,
) -> dict[str, typing.Any]:
    '''
    Build JSON-serializable `model_meta` for Pyfunc reconstruction.

    Extracts architecture configuration from `config['models']` and
    structural dataset topology from `dataspecs`, `prepared_schema`, or
    explicit `head_counts`/`band_map` arguments. Optionally embeds
    `image_stats` and `class_names` for self-contained raster serving.

    Args:
        config:
            Resolved run configuration mapping containing `'models'` and
            `'session.dataloader.patch_size'`.
        dataspecs:
            Optional in-memory `DataSpecs` instance.
        prepared_schema:
            Optional loaded `prepared_schema` payload when `dataspecs`
            is omitted or supplying `image_stats` / `class_names`.
        head_counts:
            Optional fallback mapping `{head_name: num_classes}`.
        band_map:
            Optional fallback mapping `{band_name: channel_index}`.
        height_width:
            Optional spatial height/width override for dummy validation.
        domain_ids_num:
            Discrete domain cardinality override when using fallbacks.
        domain_vec_dim:
            Continuous domain vector width override for fallbacks.
        image_stats:
            Optional per-band normalization statistics mapping.
        class_names:
            Optional per-head human-readable class-name mapping.

    Returns:
        dict[str, typing.Any]:
            Validated `pyfunc_model_meta/v0.2.0` JSON dictionary.
    '''
    cfg_dict = _to_plain_dict(config)
    models_dict = _to_plain_dict(cfg_dict['models'])
    patch_size = int(cfg_dict['session']['dataloader']['patch_size'])

    if dataspecs is not None:
        meta = _meta_from_dataspecs(
            patch_size=patch_size,
            models_dict=models_dict,
            dataspecs=dataspecs,
        )
    elif prepared_schema is not None:
        inferred = geopipe.build_inference_dataspec(
            prepared_schema,
            patch_size=patch_size,
            height_width=height_width,
            domain_ids_num=domain_ids_num,
            domain_vec_dim=domain_vec_dim,
            name='pyfunc_inference',
        )
        meta = _meta_from_dataspecs(
            patch_size=patch_size,
            models_dict=models_dict,
            dataspecs=inferred,
        )
    elif head_counts is not None and band_map is not None:
        resolved_counts = {str(h): [1] * int(n) for h, n in head_counts.items()}
        meta = {
            'schema_id': MODEL_META_SCHEMA_ID,
            'patch_size': patch_size,
            'height_width': int(height_width or patch_size),
            'models': models_dict,
            'band_map': {str(k): int(v) for k, v in band_map.items()},
            'image_array_key': 'image',
            'label_array_key': 'label',
            'ignore_index': 255,
            'class_counts': resolved_counts,
            'logits_adjust': {
                h: [0.0] * len(v) for h, v in resolved_counts.items()
            },
            'head_parent': {h: None for h in resolved_counts},
            'head_parent_cls': {h: None for h in resolved_counts},
            'domain_ids_num': int(domain_ids_num),
            'domain_vec_dim': int(domain_vec_dim),
        }
    else:
        raise ValueError(
            'Provide dataspecs, prepared_schema, or both head_counts '
            'and band_map to build model_meta.'
        )

    _attach_optional_serving_meta(
        meta,
        prepared_schema=prepared_schema,
        image_stats=image_stats,
        class_names=class_names,
    )
    _validate_model_meta(meta)
    return meta


def load_pyfunc_inference_bundle(
    model_uri: str,
    *,
    device: str | None = None,
) -> tuple[core.MultiheadModelLike, dict[str, typing.Any]]:
    '''
    Load a `MultiheadModelLike` and `model_meta` from an MLflow URI.

    Args:
        model_uri:
            MLflow or Unity Catalog model URI (e.g., `'models:/...'`).
        device:
            Optional target execution device override.

    Returns:
        tuple[core.MultiheadModelLike, dict[str, typing.Any]]:
            Reconstructed model in `eval()` mode and its metadata dict.

    Raises:
        TypeError:
            If the loaded MLflow model is not a `LandsegPyfuncModel`.
        RuntimeError:
            If the unwrapped model or metadata is uninitialized.
    '''
    loaded = mlflow.pyfunc.load_model(model_uri)
    impl = loaded.unwrap_python_model()
    if not isinstance(impl, LandsegPyfuncModel):
        raise TypeError(
            f'Expected LandsegPyfuncModel from {model_uri!r}, '
            f'got {type(impl).__name__}'
        )
    if impl.model is None or impl.model_meta is None:
        raise RuntimeError(
            f'Loaded LandsegPyfuncModel from {model_uri!r} is uninitialized.'
        )
    model = impl.model
    if device is not None:
        model.to(runtime.resolve_device(device))
    model.eval()
    return model, dict(impl.model_meta)


def build_model_signature_and_example(
    model_meta: typing.Mapping[str, typing.Any],
    *,
    batch_size: int = 1,
    patch_size: int | None = None,
) -> tuple[mlflow.models.ModelSignature, dict[str, numpy.ndarray]]:
    '''
    Construct explicit MLflow signature and dummy patch example.

    Args:
        model_meta:
            Serialized model construction metadata dictionary.
        batch_size:
            Batch dimension used for the synthetic input example.
        patch_size:
            Optional spatial patch size override for input example.

    Returns:
        tuple[mlflow.models.ModelSignature, dict[str, numpy.ndarray]]:
            MLflow `ModelSignature` and numpy patch `input_example`.
    '''
    _validate_model_meta(model_meta)
    num_channels = len(model_meta['band_map'])
    spatial = int(patch_size or model_meta['patch_size'])

    input_specs: list[mlflow.types.ColSpec | mlflow.types.TensorSpec] = [
        mlflow.types.TensorSpec(
            numpy.dtype('float32'),
            (-1, num_channels, -1, -1),
            name='image',
        )
    ]
    example: dict[str, numpy.ndarray] = {
        'image': numpy.zeros(
            (batch_size, num_channels, spatial, spatial),
            dtype=numpy.float32,
        )
    }

    models_dict = model_meta['models']
    reg = models_dict.get('conditioner_registry', {})
    active_conds = [
        reg.get(name, {}) for name in models_dict.get('conditioners', [])
    ]
    ids_num = int(model_meta.get('domain_ids_num', 0))
    vec_dim = int(model_meta.get('domain_vec_dim', 0))

    if ids_num > 0 and any(c.get('use_ids', False) for c in active_conds):
        input_specs.append(
            mlflow.types.TensorSpec(
                numpy.dtype('int64'),
                (-1,),
                name='ids_domain',
            )
        )
        example['ids_domain'] = numpy.zeros((batch_size,), dtype=numpy.int64)

    if vec_dim > 0 and any(c.get('use_vec', False) for c in active_conds):
        input_specs.append(
            mlflow.types.TensorSpec(
                numpy.dtype('float32'),
                (-1, vec_dim),
                name='vec_domain',
            )
        )
        example['vec_domain'] = numpy.zeros(
            (batch_size, vec_dim),
            dtype=numpy.float32,
        )

    output_specs: list[mlflow.types.ColSpec | mlflow.types.TensorSpec] = [
        mlflow.types.TensorSpec(
            numpy.dtype('float32'),
            (-1, len(counts), -1, -1),
            name=str(head),
        )
        for head, counts in model_meta['class_counts'].items()
    ]
    signature = mlflow.models.ModelSignature(
        inputs=mlflow.types.Schema(input_specs),
        outputs=mlflow.types.Schema(output_specs),
    )
    return signature, example


# ----- private helpers
def _to_plain_dict(obj: typing.Any) -> dict[str, typing.Any]:
    '''Convert structured config or mapping to plain JSON dict.'''
    if omegaconf.OmegaConf.is_config(obj):
        converted = omegaconf.OmegaConf.to_container(obj, resolve=True)
        assert isinstance(converted, dict)
        return {str(k): v for k, v in converted.items()}
    if hasattr(obj, '__dataclass_fields__'):
        cfg = omegaconf.OmegaConf.structured(obj)
        converted = omegaconf.OmegaConf.to_container(cfg, resolve=True)
        assert isinstance(converted, dict)
        return {str(k): v for k, v in converted.items()}
    if isinstance(obj, collections.abc.Mapping):
        return dict(obj)
    raise TypeError(f'Expected mapping or structured config, got {type(obj)}')


def _meta_from_dataspecs(
    *,
    patch_size: int,
    models_dict: dict[str, typing.Any],
    dataspecs: core.DataSpecs,
) -> dict[str, typing.Any]:
    '''Extract `model_meta` payload from an in-memory `DataSpecs`.'''
    raw_bands = dataspecs.meta.image_specs.band_map
    return {
        'schema_id': MODEL_META_SCHEMA_ID,
        'patch_size': int(patch_size),
        'height_width': int(dataspecs.meta.image_specs.height_width),
        'models': models_dict,
        'band_map': {str(k): int(v) for k, v in raw_bands.items()},
        'image_array_key': str(dataspecs.meta.image_specs.array_key),
        'label_array_key': str(dataspecs.meta.label_specs.array_key),
        'ignore_index': int(dataspecs.meta.label_specs.ignore_index),
        'class_counts': {
            str(h): [int(c) for c in counts]
            for h, counts in dataspecs.heads.class_counts.items()
        },
        'logits_adjust': {
            str(h): [float(x) for x in vals]
            for h, vals in dataspecs.heads.logits_adjust.items()
        },
        'head_parent': {
            str(h): (str(p) if p is not None else None)
            for h, p in dataspecs.heads.head_parent.items()
        },
        'head_parent_cls': {
            str(h): (int(c) if c is not None else None)
            for h, c in dataspecs.heads.head_parent_cls.items()
        },
        'domain_ids_num': int(dataspecs.domains.ids_num),
        'domain_vec_dim': int(dataspecs.domains.vec_dim),
    }


def _attach_optional_serving_meta(
    meta: dict[str, typing.Any],
    *,
    prepared_schema: typing.Mapping[str, typing.Any] | None,
    image_stats: (
        typing.Mapping[str, typing.Mapping[str, typing.Any]] | None
    ),
    class_names: typing.Mapping[str, typing.Any] | None,
) -> None:
    '''Embed optional `image_stats` and `class_names` for serving.'''
    resolved_stats = (
        image_stats
        if image_stats is not None
        else (
            prepared_schema.get('image_stats')
            if prepared_schema is not None
            else None
        )
    )
    resolved_names = (
        class_names
        if class_names is not None
        else (
            prepared_schema.get('heads', {}).get('class_names')
            if prepared_schema is not None
            else None
        )
    )
    if resolved_stats is not None:
        meta['image_stats'] = _to_plain_dict(resolved_stats)
    if resolved_names is not None:
        meta['class_names'] = _to_plain_dict(resolved_names)


def _validate_model_meta(meta: typing.Mapping[str, typing.Any]) -> None:
    '''Validate structural invariants of a `pyfunc_model_meta` payload.'''
    if meta.get('schema_id') not in _SUPPORTED_META_SCHEMA_IDS:
        raise ValueError(
            f'Unsupported model_meta schema_id: {meta.get("schema_id")!r}'
        )
    required = (
        'patch_size',
        'height_width',
        'models',
        'band_map',
        'class_counts',
        'logits_adjust',
        'head_parent',
        'head_parent_cls',
        'domain_ids_num',
        'domain_vec_dim',
    )
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError(f'model_meta missing required keys: {missing}')
    if not meta['band_map']:
        raise ValueError('model_meta band_map cannot be empty')
    if not meta['class_counts']:
        raise ValueError('model_meta class_counts cannot be empty')


def _dataspecs_from_meta(
    meta: typing.Mapping[str, typing.Any],
) -> core.DataSpecs:
    '''Reconstruct minimal inference `core.DataSpecs` without data files.'''
    return core.DataSpecs(
        name='pyfunc_inference',
        mode='test_only',
        meta=core.Meta(
            blk_bytes=0,
            test_blks_grid=(0, 0),
            label_color_map=None,
            image_specs=core.Meta.Image(
                height_width=int(meta['height_width']),
                array_key=str(meta.get('image_array_key', 'image')),
                band_map={str(k): int(v) for k, v in meta['band_map'].items()},
            ),
            label_specs=core.Meta.Label(
                ignore_index=int(meta.get('ignore_index', 255)),
                array_key=str(meta.get('label_array_key', 'label')),
            ),
        ),
        heads=core.Heads(
            class_counts={
                str(h): [int(c) for c in v]
                for h, v in meta['class_counts'].items()
            },
            logits_adjust={
                str(h): [float(x) for x in v]
                for h, v in meta['logits_adjust'].items()
            },
            head_parent=dict(meta['head_parent']),
            head_parent_cls=dict(meta['head_parent_cls']),
        ),
        splits=core.Splits(train={}, val={}, test={}),
        domains=core.Domains(
            train={'ids_domain': None, 'vec_domain': None},
            val={'ids_domain': None, 'vec_domain': None},
            test={'ids_domain': None, 'vec_domain': None},
            ids_num=int(meta['domain_ids_num']),
            vec_dim=int(meta['domain_vec_dim']),
        ),
    )


def _models_config_from_dict(
    raw_models: typing.Mapping[str, typing.Any],
) -> configs.ModelsConfig:
    '''Reconstruct structured `ModelsConfig` from a JSON dictionary.'''
    base = omegaconf.OmegaConf.structured(configs.RootConfig)
    merged = omegaconf.OmegaConf.merge(
        base,
        omegaconf.OmegaConf.create({'models': dict(raw_models)}),
    )
    resolved = omegaconf.OmegaConf.to_object(merged)
    assert isinstance(resolved, configs.RootConfig)
    return resolved.models


def _coerce_model_inputs(
    model_input: typing.Any,
) -> tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None]:
    '''Normalize ndarray, mapping, or DataFrame inputs into numpy arrays.'''
    if isinstance(model_input, numpy.ndarray):
        x_arr = numpy.asarray(model_input, dtype=numpy.float32)
        ids_arr: numpy.ndarray | None = None
        vec_arr: numpy.ndarray | None = None
    elif isinstance(model_input, pandas.DataFrame):
        x_arr, ids_arr, vec_arr = _coerce_dataframe_input(model_input)
    elif isinstance(model_input, collections.abc.Mapping):
        x_arr, ids_arr, vec_arr = _coerce_mapping_input(model_input)
    else:
        raise TypeError(
            f'Unsupported model_input type: {type(model_input).__name__}'
        )

    if x_arr.ndim != 4:
        raise ValueError(
            f'Expected 4D image input (B, C, H, W), got shape {x_arr.shape}'
        )
    if not numpy.isfinite(x_arr).all():
        raise ValueError('Model input contains non-finite values')
    return x_arr, ids_arr, vec_arr


def _coerce_dataframe_input(
    df: pandas.DataFrame,
) -> tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None]:
    '''Extract patch image and optional domain columns from a DataFrame.'''
    if 'image' not in df.columns or df.empty:
        raise ValueError(
            "DataFrame model_input must be non-empty with 'image' column"
        )
    patches = [numpy.asarray(v, dtype=numpy.float32) for v in df['image']]
    x_arr = numpy.stack(patches, axis=0)
    ids_arr = (
        df['ids_domain'].to_numpy(dtype=numpy.int64)
        if 'ids_domain' in df.columns
        else None
    )
    vec_arr = (
        numpy.stack(
            [numpy.asarray(v, dtype=numpy.float32) for v in df['vec_domain']],
            axis=0,
        )
        if 'vec_domain' in df.columns
        else None
    )
    return x_arr, ids_arr, vec_arr


def _coerce_mapping_input(
    mapping: typing.Mapping[str, typing.Any],
) -> tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None]:
    '''Extract patch image and optional domain tensors from a mapping.'''
    raw_x = mapping.get('image')
    if raw_x is None:
        raw_x = mapping.get('x')
    if raw_x is None:
        raise KeyError("Mapping model_input must include 'image' key")
    x_arr = numpy.asarray(raw_x, dtype=numpy.float32)
    ids_raw = mapping.get('ids_domain')
    vec_raw = mapping.get('vec_domain')
    ids_arr = (
        numpy.asarray(ids_raw, dtype=numpy.int64)
        if ids_raw is not None
        else None
    )
    vec_arr = (
        numpy.asarray(vec_raw, dtype=numpy.float32)
        if vec_raw is not None
        else None
    )
    return x_arr, ids_arr, vec_arr
