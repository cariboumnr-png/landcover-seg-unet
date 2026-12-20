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
Geospatial tiled raster inference pipeline (`model-predict`).

Public APIs:
    - `ModelPrediction`: End-to-end tiled GeoTIFF prediction pipeline.
'''

# standard imports
import contextlib
import dataclasses
import datetime
import pathlib
import typing
# local imports
import landseg
import landseg._constants as c
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution.pipelines.base as base
import landseg.geopipe as geopipe
import landseg.mlops as mlops
import landseg.models as models
import landseg.runtime as runtime
import landseg.session as session
import landseg.study as study
import landseg.visual as visual

# ----- private constants
_PREVIEW_MAX_SIDE = 1024


# ----- private dataclasses
@dataclasses.dataclass(frozen=True)
class _PredictionBundle:
    '''Resolved model, normalization stats, and provenance metadata.'''
    model: core.MultiheadModelLike
    band_map: dict[str, int]
    image_stats: dict[str, dict[str, typing.Any]]
    class_names: dict[str, typing.Any] | None
    source_kind: str
    lineage: dict[str, typing.Any]


# ----- public classes
class ModelPrediction(base.BasePipeline):
    '''Run strip-bounded tiled inference and emit georeferenced outputs.'''
    pipeline_name: str = 'model-predict'
    pipeline_paths: artifacts.PredictionPaths

    def _resolve_pipeline_paths(self) -> None:
        '''Resolve run-scoped prediction artifact paths.'''
        self.pipeline_paths = self.artifact_paths.predictions

    def run(self) -> dict[str, typing.Any]:
        '''
        Execute tiled geospatial raster inference end to end.

        Returns:
            dict[str, typing.Any]:
                Persisted `prediction_record/v0.1.0` envelope payload.
        '''
        self._initialize_run()
        logger = runtime.Logger(
            name=f'{self.pipeline_name}.{self.pipeline_paths.run_id}',
            log_file=self.pipeline_paths.log_file,
            console_lvl=self.console_level,
            enable_file_log=True,
        )
        try:
            return self._execute(logger)
        finally:
            logger.close()

    def _execute(self, logger: runtime.Logger) -> dict[str, typing.Any]:
        '''Run inference streaming, writer exports, and record writing.'''
        pred_cfg = self.config.session.prediction
        assert pred_cfg.input_raster is not None
        input_path = pathlib.Path(pred_cfg.input_raster)
        info = geopipe.get_info(input_path)
        device = runtime.resolve_device(self.config.session.device)

        logger.log_sep()
        logger.info(f'[START] model-predict on {input_path}')
        bundle = self._resolve_bundle(device)
        logger.info(
            f'Resolved model source={bundle.source_kind} on device={device}'
        )

        head_files, tile_count = self._stream_predictions(
            input_path=input_path,
            info=info,
            bundle=bundle,
            device=device,
        )
        record = _build_prediction_record(
            run_id=self.pipeline_paths.run_id,
            input_path=input_path,
            info=info,
            pred_cfg=pred_cfg,
            bundle=bundle,
            head_files=head_files,
            tile_count=tile_count,
        )
        ctrl = artifacts.Controller[dict[str, typing.Any]](
            self.pipeline_paths.record,
            schema_id=artifacts.PREDICTION_RECORD_SCHEMA_ID,
        )
        ctrl.persist(record)
        logger.info(
            f'[COMPLETE] model-predict ({tile_count} tile(s)) -> '
            f'{self.pipeline_paths.record}'
        )
        logger.log_sep()
        return record

    def _resolve_bundle(self, device: str) -> _PredictionBundle:
        '''Resolve model weights, band map, and normalization stats.'''
        pred_cfg = self.config.session.prediction
        source = pred_cfg.resolved_model_source
        if source is None:
            raise ValueError('No prediction model source configured.')
        if source == 'mlflow':
            return self._load_mlflow_bundle(device)
        if source == 'baseline':
            return self._load_baseline_bundle(device)
        return self._load_checkpoint_bundle(device)

    def _load_mlflow_bundle(self, device: str) -> _PredictionBundle:
        '''Load model and metadata from an MLflow pyfunc model URI.'''
        uri = (self.config.session.prediction.mlflow_model_uri or '').strip()
        model, meta = mlops.load_pyfunc_inference_bundle(uri, device=device)
        models_meta = meta.get('models', {})
        conds = (
            models_meta.get('conditioners', [])
            if isinstance(models_meta, dict)
            else []
        )
        if (
            'concat' in conds
            and int(meta.get('domain_ids_num', 0)) > 0
            and int(meta.get('domain_vec_dim', 0)) > 0
        ):
            raise NotImplementedError(
                f'MLflow model {uri!r} uses concat domain conditioning, '
                'which model-predict does not yet support (see ADR-0074).'
            )
        band_map = {str(k): int(v) for k, v in meta['band_map'].items()}

        raw_stats = meta.get('image_stats')
        stats_source = 'mlflow_model_meta'
        if not isinstance(raw_stats, dict) or not raw_stats:
            prepared = self._try_load_prepared_schema()
            raw_stats = prepared.get('image_stats') if prepared else None
            stats_source = 'prepared_schema_fallback'
        if not isinstance(raw_stats, dict) or not raw_stats:
            raise ValueError(
                f'MLflow model {uri!r} lacks image_stats and no '
                'data_preparation.schema fallback is available.'
            )

        raw_names = meta.get('class_names')
        class_names = dict(raw_names) if isinstance(raw_names, dict) else None
        return _PredictionBundle(
            model=model,
            band_map=band_map,
            image_stats=_copy_stats(raw_stats),
            class_names=class_names,
            source_kind='mlflow',
            lineage={
                'mlflow_model_uri': uri,
                'meta_schema_id': meta.get('schema_id'),
                'stats_source': stats_source,
            },
        )

    def _load_baseline_bundle(self, device: str) -> _PredictionBundle:
        '''Load model checkpoint and config from a baseline catalog entry.'''
        entry_id = (
            self.config.session.prediction.baseline_entry_id or ''
        ).strip()
        models_cfg, train_patch_size, ckpt_path, run_rel = (
            _resolve_baseline_artifact(
                self.artifact_paths.catalog,
                entry_id,
            )
        )
        prepared = self._load_prepared_schema()
        model = _build_and_load_model(
            dataspecs=geopipe.build_inference_dataspec(
                prepared,
                patch_size=train_patch_size,
                name='prediction_inference',
            ),
            models_cfg=models_cfg,
            patch_size=train_patch_size,
            ckpt_path=ckpt_path,
            device=device,
        )
        return _build_schema_bundle(
            model=model,
            prepared=prepared,
            source_kind='baseline',
            lineage={
                'baseline_entry_id': entry_id,
                'representative_run': run_rel,
                'checkpoint': str(ckpt_path),
            },
        )

    def _load_checkpoint_bundle(self, device: str) -> _PredictionBundle:
        '''Load model from a direct checkpoint path and prepared schema.'''
        ckpt_raw = self.config.session.prediction.checkpoint
        assert ckpt_raw is not None
        ckpt_path = pathlib.Path(ckpt_raw)
        prepared = self._load_prepared_schema()
        train_patch_size = _resolve_checkpoint_patch_size(
            ckpt_path,
            fallback=self.config.session.prediction.patch_size,
        )
        dataspecs = geopipe.build_inference_dataspec(
            prepared,
            patch_size=train_patch_size,
            name='prediction_inference',
        )
        model = _build_and_load_model(
            dataspecs=dataspecs,
            models_cfg=self.config.models,
            patch_size=train_patch_size,
            ckpt_path=ckpt_path,
            device=device,
        )
        return _build_schema_bundle(
            model=model,
            prepared=prepared,
            source_kind='checkpoint',
            lineage={'checkpoint': str(ckpt_path)},
        )

    def _try_load_prepared_schema(self) -> dict[str, typing.Any] | None:
        '''Load prepared schema if configured and present, else `None`.'''
        try:
            schema_fp = self.artifact_paths.data_preparation.schema
        except ValueError:
            return None
        if not schema_fp.is_file():
            return None
        return artifacts.Controller[dict[str, typing.Any]](schema_fp).fetch()

    def _load_prepared_schema(self) -> dict[str, typing.Any]:
        '''Load required prepared schema JSON dictionary.'''
        schema_fp = self.artifact_paths.data_preparation.schema
        payload = artifacts.Controller[dict[str, typing.Any]](schema_fp).fetch()
        assert isinstance(payload, dict)
        return payload

    def _stream_predictions(
        self,
        *,
        input_path: pathlib.Path,
        info: typing.Any,
        bundle: _PredictionBundle,
        device: str,
    ) -> tuple[dict[str, dict[str, typing.Any]], int]:
        '''Stream tiles through inference engine into staged GeoTIFFs.'''
        pred_cfg = self.config.session.prediction
        tags = {
            'LANDSEG_VERSION': landseg.__version__,
            'MODEL_SOURCE': bundle.source_kind,
            'CLASS_INDEX_OFFSET': str(pred_cfg.class_index_offset),
            'BLEND_MODE': pred_cfg.blend_mode,
        }
        writers: dict[str, dict[str, geopipe.TiledGeoTIFFWriter]] = {}
        tile_count = 0

        with contextlib.ExitStack() as stack:
            engine = stack.enter_context(
                session.TiledInferenceEngine(
                    bundle.model,
                    raster_height=info.height,
                    raster_width=info.width,
                    patch_size=pred_cfg.patch_size,
                    overlap=pred_cfg.overlap,
                    blend_mode=pred_cfg.blend_mode,
                    batch_size=pred_cfg.batch_size,
                    device=device,
                    use_amp=pred_cfg.use_amp,
                    active_heads=pred_cfg.heads,
                    class_index_offset=pred_cfg.class_index_offset,
                    nodata_value=pred_cfg.nodata_value,
                    export_confidence=pred_cfg.export_confidence,
                    export_entropy=pred_cfg.export_entropy,
                )
            )
            for tile in geopipe.iter_tiled_windows(
                input_path,
                patch_size=pred_cfg.patch_size,
                overlap=pred_cfg.overlap,
                valid_mask_path=pred_cfg.valid_mask,
                band_map=bundle.band_map,
                band_order=pred_cfg.band_order,
                band_stats=bundle.image_stats,
            ):
                tile_count += 1
                strips = engine.submit_tile(
                    row_off=tile.row_off,
                    col_off=tile.col_off,
                    valid_h=tile.valid_h,
                    valid_w=tile.valid_w,
                    patch=tile.patch,
                    valid_mask=tile.valid_mask,
                )
                self._write_strips(stack, writers, strips, info, tags)
            self._write_strips(stack, writers, engine.flush(), info, tags)

        head_files = self._collect_head_artifacts(sorted(writers.keys()))
        return head_files, tile_count

    def _write_strips(  # pylint: disable=too-many-arguments
        self,
        stack: contextlib.ExitStack,
        writers: dict[str, dict[str, geopipe.TiledGeoTIFFWriter]],
        strips: list[session.StripPrediction],
        info: typing.Any,
        tags: dict[str, str],
    ) -> None:
        '''Write finalized row strips into lazily opened head writers.'''
        for strip in strips:
            for head, cls_arr in strip.class_maps.items():
                head_writers = writers.get(head)
                if head_writers is None:
                    head_writers = self._open_head_writers(
                        stack,
                        head=head,
                        info=info,
                        tags=tags,
                    )
                    writers[head] = head_writers
                head_writers['class'].write_strip(strip.row_off, cls_arr)
                if 'confidence' in head_writers:
                    head_writers['confidence'].write_strip(
                        strip.row_off,
                        strip.confidence_maps[head],
                    )
                if 'entropy' in head_writers:
                    head_writers['entropy'].write_strip(
                        strip.row_off,
                        strip.entropy_maps[head],
                    )

    def _open_head_writers(
        self,
        stack: contextlib.ExitStack,
        *,
        head: str,
        info: typing.Any,
        tags: dict[str, str],
    ) -> dict[str, geopipe.TiledGeoTIFFWriter]:
        '''Open staged GeoTIFF writers for one prediction head.'''
        pred_cfg = self.config.session.prediction
        scratch_dir = self.config.execution.scratch_dir
        common: dict[str, typing.Any] = {
            'width': info.width,
            'height': info.height,
            'crs': info.crs,
            'transform': info.transform,
            'compress': pred_cfg.compress,
            'scratch_dir': scratch_dir,
            'tags': tags,
        }
        head_writers: dict[str, geopipe.TiledGeoTIFFWriter] = {
            'class': stack.enter_context(
                geopipe.TiledGeoTIFFWriter(
                    self.pipeline_paths.class_map(head),
                    dtype='uint8',
                    nodata=pred_cfg.nodata_value,
                    band_description=f'{head}_class',
                    **common,
                )
            )
        }
        if pred_cfg.export_confidence:
            head_writers['confidence'] = stack.enter_context(
                geopipe.TiledGeoTIFFWriter(
                    self.pipeline_paths.confidence_map(head),
                    dtype='float32',
                    nodata=float('nan'),
                    band_description=f'{head}_confidence',
                    **common,
                )
            )
        if pred_cfg.export_entropy:
            head_writers['entropy'] = stack.enter_context(
                geopipe.TiledGeoTIFFWriter(
                    self.pipeline_paths.entropy_map(head),
                    dtype='float32',
                    nodata=float('nan'),
                    band_description=f'{head}_entropy',
                    **common,
                )
            )
        return head_writers

    def _collect_head_artifacts(
        self,
        heads: list[str],
    ) -> dict[str, dict[str, typing.Any]]:
        '''Collect output paths, optional previews, and SHA-256 digests.'''
        pred_cfg = self.config.session.prediction
        artifacts_map: dict[str, dict[str, typing.Any]] = {}
        for head in heads:
            cls_fp = self.pipeline_paths.class_map(head)
            entry: dict[str, typing.Any] = {
                'class_map': str(cls_fp),
                'class_map_sha256': artifacts.Controller.get_sha256(cls_fp),
            }
            if pred_cfg.export_confidence:
                conf_fp = self.pipeline_paths.confidence_map(head)
                entry['confidence_map'] = str(conf_fp)
                entry['confidence_map_sha256'] = (
                    artifacts.Controller.get_sha256(conf_fp)
                )
            if pred_cfg.export_entropy:
                ent_fp = self.pipeline_paths.entropy_map(head)
                entry['entropy_map'] = str(ent_fp)
                entry['entropy_map_sha256'] = (
                    artifacts.Controller.get_sha256(ent_fp)
                )
            if pred_cfg.export_preview:
                preview_fp = self.pipeline_paths.preview_plot(head)
                overview = geopipe.read_overview(
                    cls_fp,
                    band=1,
                    max_side=_PREVIEW_MAX_SIDE,
                )
                visual.save_class_preview(
                    overview,
                    preview_fp,
                    class_index_offset=pred_cfg.class_index_offset,
                    nodata_value=pred_cfg.nodata_value,
                )
                entry['preview_plot'] = str(preview_fp)
            artifacts_map[head] = entry
        return artifacts_map


# ----- private helpers
def _resolve_baseline_artifact(
    cat_paths: artifacts.CatalogPaths,
    entry_id: str,
) -> tuple[configs.ModelsConfig, int, pathlib.Path, str]:
    '''Resolve model config, patch size, checkpoint, and run relpath.'''
    catalog = study.BaselineCatalog(cat_paths)
    entry = catalog.get(entry_id)
    entry_cfg = catalog.resolve_entry_config(entry)
    entry_root = configs.RootConfig.from_dict(entry_cfg)
    train_patch_size = int(entry_root.session.dataloader.patch_size)
    _, run_rel, ckpt_path = catalog.resolve_representative_run(entry)
    return entry_root.models, train_patch_size, ckpt_path, run_rel


def _resolve_checkpoint_patch_size(
    ckpt_path: pathlib.Path,
    *,
    fallback: int,
) -> int:
    '''Read training `patch_size` from sibling run `config.json`.'''
    if ckpt_path.parent.name != 'checkpoints':
        return fallback
    cfg_fp = ckpt_path.parent.parent / 'config.json'
    if not cfg_fp.is_file():
        return fallback
    try:
        payload = artifacts.Controller[dict[str, typing.Any]](cfg_fp).fetch()
        raw_ps = payload['session']['dataloader']['patch_size']
        return int(raw_ps)
    except (artifacts.ArtifactError, KeyError, TypeError, ValueError):
        return fallback


def _build_and_load_model(
    *,
    dataspecs: core.DataSpecs,
    models_cfg: configs.ModelsConfig,
    patch_size: int,
    ckpt_path: pathlib.Path,
    device: str,
) -> core.MultiheadModelLike:
    '''Instantiate multi-head UNet and restore checkpoint weights.'''
    model = models.build_multihead_unet(
        patch_size=patch_size,
        dataspecs=dataspecs,
        unet_backbone_config=models_cfg.unet_backbone_config,
        conditioning_config=models_cfg.conditioning_config,
        enable_clamp=models_cfg.numeric_safety.enable_clamp,
        clamp_range=models_cfg.numeric_safety.clamp_range,
    )
    artifacts.load_checkpoint(
        model=model,
        fpath=ckpt_path,
        map_device=device,
    )
    model.to(device)
    model.eval()
    return model


def _build_schema_bundle(
    *,
    model: core.MultiheadModelLike,
    prepared: dict[str, typing.Any],
    source_kind: str,
    lineage: dict[str, typing.Any],
) -> _PredictionBundle:
    '''Assemble `_PredictionBundle` backed by a `prepared_schema` payload.'''
    band_map = {
        str(k): int(v) for k, v in prepared['image_band_mapping'].items()
    }
    raw_names = prepared.get('heads', {}).get('class_names')
    class_names = dict(raw_names) if isinstance(raw_names, dict) else None
    return _PredictionBundle(
        model=model,
        band_map=band_map,
        image_stats=_copy_stats(prepared['image_stats']),
        class_names=class_names,
        source_kind=source_kind,
        lineage=lineage,
    )


def _copy_stats(
    raw_stats: typing.Mapping[str, typing.Mapping[str, typing.Any]],
) -> dict[str, dict[str, typing.Any]]:
    '''Copy per-band normalization statistics into plain dicts.'''
    return {str(k): dict(v) for k, v in raw_stats.items()}


def _build_prediction_record(  # pylint: disable=too-many-arguments
    *,
    run_id: str,
    input_path: pathlib.Path,
    info: typing.Any,
    pred_cfg: typing.Any,
    bundle: _PredictionBundle,
    head_files: dict[str, dict[str, typing.Any]],
    tile_count: int,
) -> dict[str, typing.Any]:
    '''Assemble validated `prediction_record/v0.1.0` JSON envelope.'''
    return {
        'schema_id': artifacts.PREDICTION_RECORD_SCHEMA_ID,
        'run_id': run_id,
        'status': 'COMPLETED',
        'created_at': datetime.datetime.now().strftime(c.TF_ISO8601),
        'landseg_version': landseg.__version__,
        'model_source': bundle.source_kind,
        'lineage': bundle.lineage,
        'input': {
            'raster': str(input_path),
            'valid_mask': pred_cfg.valid_mask,
            'width': info.width,
            'height': info.height,
            'count': info.count,
            'crs': str(info.crs),
            'transform': list(info.transform)[:6],
            'band_map': bundle.band_map,
        },
        'tiling': {
            'patch_size': pred_cfg.patch_size,
            'overlap': pred_cfg.overlap,
            'blend_mode': pred_cfg.blend_mode,
            'batch_size': pred_cfg.batch_size,
            'tile_count': tile_count,
        },
        'output': {
            'class_index_offset': pred_cfg.class_index_offset,
            'nodata_value': pred_cfg.nodata_value,
            'compress': pred_cfg.compress,
            'heads': head_files,
        },
    }
