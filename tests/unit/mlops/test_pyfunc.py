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

'''Unit tests for `landseg.mlops.pyfunc` (MLflow Pyfunc wrapper).'''

# standard imports
import json
import pathlib
import types
# third-party imports
import mlflow.pyfunc
import numpy
import omegaconf
import pandas
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.mlops as mlops
import landseg.models as models


# ----- unit tests
def test_build_model_meta_from_dataspecs_and_prepared_schema():
    '''
    Given: A model configuration paired with `DataSpecs` or
        `prepared_schema`.
    When: Calling `build_model_meta`.
    Then: Produce JSON-serializable metadata preserving head topology
        without raw dataset splits or paths.
    '''
    cfg = _make_root_config(patch_size=16)
    dataspecs = _make_dummy_dataspecs(height_width=16)
    meta = mlops.build_model_meta(config=cfg, dataspecs=dataspecs)

    roundtrip = json.loads(json.dumps(meta))
    assert roundtrip['schema_id'] == mlops.MODEL_META_SCHEMA_ID
    assert roundtrip['patch_size'] == 16
    assert roundtrip['band_map'] == {'red': 0, 'green': 1, 'blue': 2}
    assert roundtrip['class_counts'] == {
        'landcover': [10, 20, 30, 40],
        'canopy': [50, 50, 25],
    }

    prepared_schema = {
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0, 'green': 1, 'blue': 2},
        'label_stats': {
            'original': [100, 100],
            'landcover': [10, 20, 30, 40],
            'canopy': [50, 50, 25],
        },
        'heads': {
            'head_names': ['landcover', 'canopy'],
            'head_parent': {'landcover': None, 'canopy': 'landcover'},
            'head_parent_cls': {'landcover': None, 'canopy': 1},
        },
    }
    schema_meta = mlops.build_model_meta(
        config=cfg,
        prepared_schema=prepared_schema,
    )
    assert 'original' not in schema_meta['class_counts']
    assert schema_meta['head_parent']['canopy'] == 'landcover'
    assert schema_meta['head_parent_cls']['canopy'] == 1


def test_build_model_signature_and_example_tracks_conditioning():
    '''
    Given: `model_meta` without and with domain conditioning enabled.
    When: Generating the MLflow signature and input example.
    Then: Input schema exposes optional domain tensors only when active
        conditioners consume domain embeddings/vectors.
    '''
    cfg_plain = _make_root_config(patch_size=16)
    meta_plain = mlops.build_model_meta(
        config=cfg_plain,
        dataspecs=_make_dummy_dataspecs(height_width=16),
    )
    sig_plain, ex_plain = mlops.build_model_signature_and_example(meta_plain)
    assert [inp.name for inp in sig_plain.inputs] == ['image']
    assert [out.name for out in sig_plain.outputs] == ['landcover', 'canopy']
    assert ex_plain['image'].shape == (1, 3, 16, 16)

    cfg_dom = _make_root_config(patch_size=16, conditioners=['film'])
    cfg_dom.models.conditioner_registry['film'].use_ids = False
    meta_dom = mlops.build_model_meta(
        config=cfg_dom,
        dataspecs=_make_dummy_dataspecs(
            height_width=16,
            domain_ids_num=4,
            domain_vec_dim=3,
        ),
    )
    sig_dom, ex_dom = mlops.build_model_signature_and_example(meta_dom)
    assert [inp.name for inp in sig_dom.inputs] == ['image', 'vec_domain']
    assert ex_dom['vec_domain'].shape == (1, 3)


def test_pyfunc_save_load_roundtrip_matches_direct_checkpoint_inference(
    tmp_path: pathlib.Path,
):
    '''
    Given: A trained checkpoint and serialized `model_meta.json` saved
        to an MLflow pyfunc directory with no `prepared_data` on disk.
    When: Loading the saved pyfunc model and predicting on a patch.
    Then: Outputs match direct `MultiHeadUNet` checkpoint inference
        within floating-point tolerance.
    '''
    torch.manual_seed(7)
    cfg = _make_root_config(patch_size=16)
    dataspecs = _make_dummy_dataspecs(height_width=16)
    ckpt_fpath = _persist_dummy_checkpoint(
        tmp_path / 'model_ckpt.pt',
        cfg=cfg,
        dataspecs=dataspecs,
    )

    model_meta = mlops.build_model_meta(config=cfg, dataspecs=dataspecs)
    meta_fpath = tmp_path / 'model_meta.json'
    meta_fpath.write_text(json.dumps(model_meta), encoding='utf-8')

    signature, input_example = mlops.build_model_signature_and_example(
        model_meta,
    )
    pyfunc_dpath = tmp_path / 'mlflow_pyfunc'
    mlflow.pyfunc.save_model(
        path=str(pyfunc_dpath),
        python_model=mlops.LandsegPyfuncModel(device='cpu'),
        artifacts={
            'checkpoint': str(ckpt_fpath),
            'model_meta': str(meta_fpath),
        },
        signature=signature,
        input_example=input_example,
    )

    loaded = mlflow.pyfunc.load_model(str(pyfunc_dpath))
    _assert_roundtrip_matches_direct(
        loaded=loaded,
        ckpt_fpath=ckpt_fpath,
        cfg=cfg,
        dataspecs=dataspecs,
    )


def test_pyfunc_predict_dataframe_and_error_guards(tmp_path: pathlib.Path):
    '''
    Given: A `LandsegPyfuncModel` wrapper loaded from context artifacts.
    When: Passing `DataFrame` inputs or invalid artifacts or tensors.
    Then: Accept valid `DataFrame` batches and fail fast on invalid use.
    '''
    cfg = _make_root_config(patch_size=16)
    dataspecs = _make_dummy_dataspecs(height_width=16)
    ckpt_fpath = _persist_dummy_checkpoint(
        tmp_path / 'ckpt.pt',
        cfg=cfg,
        dataspecs=dataspecs,
    )
    meta_fpath = tmp_path / 'model_meta.json'
    meta_fpath.write_text(
        json.dumps(mlops.build_model_meta(config=cfg, dataspecs=dataspecs)),
        encoding='utf-8',
    )

    wrapper = mlops.LandsegPyfuncModel(device='cpu')
    with pytest.raises(RuntimeError, match='not loaded'):
        wrapper.predict(None, numpy.zeros((1, 3, 16, 16), dtype=numpy.float32))
    with pytest.raises(KeyError, match='model_meta'):
        wrapper.load_context(
            types.SimpleNamespace(artifacts={'checkpoint': str(ckpt_fpath)})
        )

    wrapper.load_context(
        types.SimpleNamespace(
            artifacts={
                'checkpoint': str(ckpt_fpath),
                'model_meta': str(meta_fpath),
            }
        )
    )
    df = pandas.DataFrame({
        'image': [numpy.zeros((3, 16, 16), dtype=numpy.float32)],
    })
    out = wrapper.predict(None, df)
    assert out['landcover'].shape == (1, 4, 16, 16)

    with pytest.raises(ValueError, match='4D image'):
        wrapper.predict(None, numpy.zeros((3, 16, 16), dtype=numpy.float32))


# ----- private helpers
def _make_root_config(
    *,
    patch_size: int,
    conditioners: list[str] | None = None,
) -> configs.RootConfig:
    '''Create lightweight UNet `RootConfig` for CPU unit tests.'''
    cfg = omegaconf.OmegaConf.to_object(
        omegaconf.OmegaConf.structured(configs.RootConfig)
    )
    assert isinstance(cfg, configs.RootConfig)
    cfg.models.model_body = 'unet'
    cfg.models.bottleneck = 'conv'
    cfg.models.set_base_channel(4)
    cfg.models.conditioners = list(conditioners or [])
    cfg.session.dataloader.patch_size = patch_size
    return cfg


def _make_dummy_dataspecs(
    *,
    height_width: int,
    domain_ids_num: int = 0,
    domain_vec_dim: int = 0,
) -> core.DataSpecs:
    '''Build minimal synthetic `DataSpecs` with two prediction heads.'''
    class_counts = {
        'landcover': [10, 20, 30, 40],
        'canopy': [50, 50, 25],
    }
    return core.DataSpecs(
        name='dummy_ds',
        mode='default',
        meta=core.Meta(
            blk_bytes=0,
            test_blks_grid=(0, 0),
            label_color_map=None,
            image_specs=core.Meta.Image(
                height_width=height_width,
                array_key='image',
                band_map={'red': 0, 'green': 1, 'blue': 2},
            ),
            label_specs=core.Meta.Label(
                ignore_index=255,
                array_key='label',
            ),
        ),
        heads=core.Heads(
            class_counts=class_counts,
            logits_adjust={k: [0.0] * len(v) for k, v in class_counts.items()},
            head_parent={'landcover': None, 'canopy': 'landcover'},
            head_parent_cls={'landcover': None, 'canopy': 1},
        ),
        splits=core.Splits(train={}, val={}, test={}),
        domains=core.Domains(
            train={'ids_domain': None, 'vec_domain': None},
            val={'ids_domain': None, 'vec_domain': None},
            test={'ids_domain': None, 'vec_domain': None},
            ids_num=domain_ids_num,
            vec_dim=domain_vec_dim,
        ),
    )


def _build_test_model(
    cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
):
    '''Assemble a CPU `MultiHeadUNet` model from config and dataspecs.'''
    return models.build_multihead_unet(
        patch_size=cfg.session.dataloader.patch_size,
        dataspecs=dataspecs,
        unet_backbone_config=cfg.models.unet_backbone_config,
        conditioning_config=cfg.models.conditioning_config,
        device='cpu',
        enable_clamp=cfg.models.numeric_safety.enable_clamp,
        clamp_range=tuple(cfg.models.numeric_safety.clamp_range),
    )


def _persist_dummy_checkpoint(
    ckpt_fpath: pathlib.Path,
    *,
    cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
) -> pathlib.Path:
    '''Build a model and persist a seeded checkpoint to `ckpt_fpath`.'''
    model = _build_test_model(cfg, dataspecs)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    artifacts.save_checkpoint(
        model=model,
        fpath=ckpt_fpath,
        ckpt_meta={'metric': 0.5, 'epoch': 1, 'step': 2},
        optimizer=opt,
        scheduler=None,
    )
    return ckpt_fpath


def _assert_roundtrip_matches_direct(
    *,
    loaded: mlflow.pyfunc.PyFuncModel,
    ckpt_fpath: pathlib.Path,
    cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
) -> None:
    '''Verify MLflow pyfunc outputs match direct checkpoint inference.'''
    rng = numpy.random.default_rng(123)
    patch = rng.normal(size=(2, 3, 16, 16)).astype(numpy.float32)

    pred_dict = loaded.predict({'image': patch})
    pred_arr = loaded.predict(patch)

    rebuilt = _build_test_model(cfg, dataspecs)
    artifacts.load_checkpoint(
        model=rebuilt,
        fpath=ckpt_fpath,
        map_device='cpu',
    )
    rebuilt.eval()
    with torch.inference_mode():
        expected = rebuilt(torch.from_numpy(patch))

    assert set(pred_dict.keys()) == {'landcover', 'canopy'}
    for head, ref in expected.items():
        ref_np = ref.cpu().numpy()
        assert numpy.allclose(pred_dict[head], ref_np, atol=1e-6)
        assert numpy.allclose(pred_arr[head], ref_np, atol=1e-6)
