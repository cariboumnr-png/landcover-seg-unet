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

'''End-to-end integration tests for `model-predict` tiled inference.'''

# standard imports
import copy
import json
import pathlib
import typing
# third-party imports
import mlflow.pyfunc
import numpy
import pytest
import rasterio
import rasterio.crs
import rasterio.transform
import torch
# local imports
import landseg.adapters.api as api
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.geopipe as geopipe
import landseg.mlops as mlops
import landseg.models as models
import landseg.session as session
import landseg.study as study
import tests.fixtures.configs as fixture_configs


# ----- end-to-end tests
@pytest.mark.integration
def test_model_predict_all_sources_and_preflight_ac1_to_ac6(
    tmp_path,
    dummy_geotiff_factory,
):
    '''
    Given: A synthetic 28x24 GeoTIFF, valid mask, micro MultiHeadUNet
        checkpoint, baseline catalog entry, and saved MLflow pyfunc
        v0.2.0 bundle containing `image_stats`.
    When: Running `model-predict` across checkpoint (`batch_size=1` and
        `batch_size=4`), baseline, and MLflow modes, plus failing probes.
    Then: Verify AC-1 through AC-6: CRS/transform/nodata fidelity,
        batch-size invariance, SHA-256 records, previews, cross-source
        exact parity (including MLflow without `prepared_data`), and
        fail-fast preflight rejections.
    '''
    scene = _create_synthetic_scene(tmp_path, dummy_geotiff_factory)
    art = artifacts.ArtifactPaths.from_exp_root(scene['exp_root'])
    prepared = _persist_prepared_schema(
        art.data_preparation.schema,
        scene['stats'],
    )
    ckpt_fp, train_cfg, dataspecs = _save_micro_checkpoint(
        tmp_path,
        exp_root=scene['exp_root'],
        prepared_schema=prepared,
    )
    pyfunc_uri = _save_pyfunc_v020_model(
        tmp_path,
        train_cfg=train_cfg,
        dataspecs=dataspecs,
        ckpt_fp=ckpt_fp,
        stats=scene['stats'],
    )
    entry_id = _register_baseline_entry(
        art=art,
        train_cfg=train_cfg,
        ckpt_fp=ckpt_fp,
    )
    rec_b1, cls_b1 = _run_checkpoint_predict(
        scene,
        train_models_cfg=train_cfg.models,
        ckpt_fp=ckpt_fp,
        batch_size=1,
        with_sidecars=True,
    )
    rec_b4, cls_b4 = _run_checkpoint_predict(
        scene,
        train_models_cfg=train_cfg.models,
        ckpt_fp=ckpt_fp,
        batch_size=4,
        with_sidecars=False,
    )
    assert rec_b4['model_source'] == 'checkpoint'
    _assert_class_maps_equal(cls_b1, cls_b4)
    _assert_geotiff_and_record_contracts(scene, rec_b1, cls_b1)
    _assert_baseline_and_mlflow_parity(
        tmp_path,
        scene=scene,
        entry_id=entry_id,
        pyfunc_uri=pyfunc_uri,
        expected_cls=cls_b1,
    )
    _assert_transformer_baseline_and_head_subset(
        tmp_path,
        scene=scene,
        art=art,
        prepared_schema=prepared,
    )
    _assert_preflight_rejections(tmp_path, scene=scene, ckpt_fp=ckpt_fp)


# ----- synthetic fixtures and helpers
def _create_synthetic_scene(
    tmp_path: pathlib.Path,
    dummy_geotiff_factory: typing.Callable[..., pathlib.Path],
) -> dict[str, typing.Any]:
    '''Create a 28x24 EPSG:32617 3-band GeoTIFF with nodata and mask.'''
    exp_root = tmp_path / 'exp'
    exp_root.mkdir()
    scratch_dir = tmp_path / 'scratch'
    scratch_dir.mkdir()
    crs = rasterio.crs.CRS.from_epsg(32617)
    transform = rasterio.transform.from_origin(500000.0, 5200000.0, 10.0, 10.0)
    rng = numpy.random.default_rng(11)
    image = rng.normal(loc=5.0, scale=2.0, size=(3, 28, 24)).astype(
        numpy.float32
    )
    image[:, 0:3, 0:4] = -9999.0

    raster_fp = dummy_geotiff_factory(
        filename='input_scene.tif',
        width=24,
        height=28,
        bands=3,
        crs='EPSG:32617',
        transform=transform,
        dtype=numpy.float32,
        nodata=-9999.0,
        descriptions=('red', 'green', 'blue'),
        data_gen_func=lambda _, b: image[b - 1],
    )

    mask = numpy.ones((28, 24), dtype=numpy.uint8)
    mask[24:28, 20:24] = 0
    mask_fp = dummy_geotiff_factory(
        filename='valid_mask.tif',
        width=24,
        height=28,
        bands=1,
        crs='EPSG:32617',
        transform=transform,
        dtype=numpy.uint8,
        nodata=0,
        data_gen_func=lambda _, __: mask,
    )

    expected_invalid = (image == -9999.0).any(axis=0) | (mask == 0)
    stats = {
        'band_0': {'current_mean': 5.0, 'std': 2.0},
        'band_1': {'current_mean': 5.0, 'std': 2.0},
        'band_2': {'current_mean': 5.0, 'std': 2.0},
    }
    return {
        'exp_root': exp_root,
        'scratch_dir': scratch_dir,
        'raster_fp': raster_fp,
        'mask_fp': mask_fp,
        'crs': crs,
        'transform': transform,
        'width': 24,
        'height': 28,
        'expected_invalid': expected_invalid,
        'stats': stats,
    }


def _persist_prepared_schema(
    schema_fp: pathlib.Path,
    stats: dict[str, dict[str, float]],
) -> dict[str, typing.Any]:
    '''Persist minimal `prepared_data/schema.json` matching scene bands.'''
    payload: dict[str, typing.Any] = {
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0, 'green': 1, 'blue': 2},
        'image_stats': stats,
        'label_stats': {
            'landcover': [10, 20],
            'canopy': [5, 7, 8],
        },
        'heads': {
            'head_names': ['landcover', 'canopy'],
            'head_parent': {'landcover': None, 'canopy': None},
            'head_parent_cls': {'landcover': None, 'canopy': None},
        },
    }
    artifacts.Controller[dict[str, typing.Any]](schema_fp).persist(payload)
    return payload


def _save_micro_checkpoint(
    tmp_path: pathlib.Path,
    *,
    exp_root: pathlib.Path,
    prepared_schema: typing.Mapping[str, typing.Any],
    bottleneck: typing.Literal['conv', 'transformer'] = 'conv',
) -> tuple[pathlib.Path, configs.RootConfig, core.DataSpecs]:
    '''Build and save a deterministic micro MultiHeadUNet checkpoint.'''
    cfg = fixture_configs.make_root_config(exp_root, command='model-train')
    cfg.session.dataloader.patch_size = 16
    cfg.models.model_body = 'unet'
    cfg.models.bottleneck = bottleneck
    cfg.models.conditioners = []
    backbone_cfg = fixture_configs.make_unet_backbone_config(
        'unet',
        base_ch=4,
        bottleneck=bottleneck,
    )
    cfg.models.model_body_registry['unet'] = backbone_cfg.body
    cfg.models.bottleneck_registry[bottleneck] = backbone_cfg.bottleneck
    dataspecs = geopipe.build_inference_dataspec(
        prepared_schema,
        patch_size=16,
        name='e2e_predict',
    )
    torch.manual_seed(123)
    safety = cfg.models.numeric_safety
    model = models.build_multihead_unet(
        patch_size=16,
        dataspecs=dataspecs,
        unet_backbone_config=cfg.models.unet_backbone_config,
        conditioning_config=cfg.models.conditioning_config,
        device='cpu',
        enable_clamp=safety.enable_clamp,
        clamp_range=tuple(safety.clamp_range),
    )
    ckpt_fp = tmp_path / f'micro_{bottleneck}_best.pt'
    artifacts.save_checkpoint(
        model=model,
        fpath=ckpt_fp,
        ckpt_meta={'epoch': 1, 'step': 1, 'metric': 0.8},
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        scheduler=None,
    )
    return ckpt_fp, cfg, dataspecs


def _register_baseline_entry(
    *,
    art: artifacts.ArtifactPaths,
    train_cfg: configs.RootConfig,
    ckpt_fp: pathlib.Path,
    entry_id: str = 'unet_predict_e2e_v1',
    baseline_name: str = 'unet_predict_e2e',
) -> str:
    '''Create a completed session run and register it in BaselineCatalog.'''
    run_paths = artifacts.SessionPaths.allocate_run(art.session.root)
    run_paths.init_pipeline_folders()
    run_ckpt = run_paths.checkpoints / 'phase0_best.pt'
    run_ckpt.write_bytes(ckpt_fp.read_bytes())

    ckpt_cat = session.CheckpointCatalog(run=run_paths)
    ckpt_cat.record_save(
        'phase0',
        last_fpath=run_ckpt,
        epoch=1,
        best_fpath=run_ckpt,
        metric=0.8,
    )
    ckpt_cat.mark_phase_completed('phase0')
    ckpt_cat.persist()

    identity = session.RunRecord.build_identity(
        config_dict=train_cfg.as_dict,
        seed=42,
        deterministic=True,
        environment={'device': 'cpu'},
        preparation_paths=art.data_preparation,
        framework={
            'landseg_version': '0.8.0',
            'git_commit': 'deadbeef',
            'git_dirty': False,
        },
        started_at='2026-12-19T00:00:00Z',
    )
    rec = session.RunRecord.start(
        run=run_paths,
        identity=identity,
        selection_metric_name='iou',
    )
    rec.finalize(
        status='COMPLETED',
        final_checkpoint=run_ckpt,
        selection_metric_name='iou',
        selection_metric_value=0.8,
        completed_at='2026-12-19T00:01:00Z',
    )
    study.BaselineCatalog(art.catalog).append(
        entry_id=entry_id,
        baseline_name=baseline_name,
        spec_fingerprint=f'spec_{entry_id}',
        comparison_class='architecture_experiment',
        representative_policy='best_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(run_paths, {'iou': 0.8})],
    )
    return entry_id


def _save_pyfunc_v020_model(
    tmp_path: pathlib.Path,
    *,
    train_cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
    ckpt_fp: pathlib.Path,
    stats: dict[str, dict[str, float]],
) -> str:
    '''Save a local `pyfunc_model_meta/v0.2.0` MLflow pyfunc bundle.'''
    model_meta = mlops.build_model_meta(
        config=train_cfg.as_dict,
        dataspecs=dataspecs,
        image_stats=stats,
    )
    meta_fp = tmp_path / 'model_meta.json'
    meta_fp.write_text(json.dumps(model_meta), encoding='utf-8')
    sig, example = mlops.build_model_signature_and_example(model_meta)
    pyfunc_dir = tmp_path / 'pyfunc_v020'
    artifacts_map = {'checkpoint': str(ckpt_fp), 'model_meta': str(meta_fp)}
    mlflow.pyfunc.save_model(
        path=str(pyfunc_dir),
        python_model=mlops.LandsegPyfuncModel(device='cpu'),
        signature=sig,
        input_example=example,
        artifacts=artifacts_map,
    )
    return pyfunc_dir.as_uri()


def _run_checkpoint_predict(
    scene: dict[str, typing.Any],
    *,
    train_models_cfg: configs.ModelsConfig,
    ckpt_fp: pathlib.Path,
    batch_size: int,
    with_sidecars: bool,
) -> tuple[dict[str, typing.Any], dict[str, numpy.ndarray]]:
    '''Execute `model-predict` in checkpoint mode and read class maps.'''
    builder = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_scratch(scene['scratch_dir'])
        .set_input(scene['raster_fp'], valid_mask=scene['mask_fp'])
        .set_model(
            device='cpu',
            model_source='checkpoint',
            checkpoint=ckpt_fp,
        )
        .set_tiling(
            patch_size=16,
            overlap=4,
            blend_mode='hann',
            batch_size=batch_size,
            use_amp=False,
        )
        .set_outputs(
            class_index_offset=1,
            export_confidence=with_sidecars,
            export_entropy=with_sidecars,
            export_preview=with_sidecars,
            nodata_value=255,
        )
    )
    builder.cfg.models = copy.deepcopy(train_models_cfg)
    record = api.run(builder.running_root_config)
    return record, _read_head_class_maps(record)


def _run_baseline_predict(
    scene: dict[str, typing.Any],
    *,
    entry_id: str,
) -> tuple[dict[str, typing.Any], dict[str, numpy.ndarray]]:
    '''Execute `model-predict` via baseline catalog entry ID.'''
    builder = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_scratch(scene['scratch_dir'])
        .set_input(scene['raster_fp'], valid_mask=scene['mask_fp'])
        .set_model(
            model_source='baseline',
            baseline_entry_id=entry_id,
            device='cpu',
        )
        .set_tiling(
            patch_size=16,
            overlap=4,
            blend_mode='hann',
            batch_size=2,
            use_amp=False,
        )
        .set_outputs(class_index_offset=1, nodata_value=255)
    )
    record = api.run(builder.running_root_config)
    return record, _read_head_class_maps(record)


def _run_mlflow_predict_standalone(
    tmp_path: pathlib.Path,
    *,
    scene: dict[str, typing.Any],
    model_uri: str,
) -> tuple[dict[str, typing.Any], dict[str, numpy.ndarray]]:
    '''Execute `model-predict` via MLflow URI without prepared_data.'''
    out_dir = tmp_path / 'standalone_predictions'
    out_dir.mkdir()
    builder = (
        api.ModelPredictConfigurator(output_dpath=out_dir)
        .set_scratch(scene['scratch_dir'])
        .set_input(scene['raster_fp'], valid_mask=scene['mask_fp'])
        .set_model(
            model_source='mlflow',
            mlflow_model_uri=model_uri,
            device='cpu',
        )
        .set_tiling(
            patch_size=16,
            overlap=4,
            blend_mode='hann',
            batch_size=3,
            use_amp=False,
        )
        .set_outputs(class_index_offset=1, nodata_value=255)
    )
    record = api.run(builder.running_root_config)
    return record, _read_head_class_maps(record)


def _read_head_class_maps(
    record: dict[str, typing.Any],
) -> dict[str, numpy.ndarray]:
    '''Read exported class map GeoTIFF arrays from a prediction record.'''
    out: dict[str, numpy.ndarray] = {}
    for head, info in record['output']['heads'].items():
        with rasterio.open(info['class_map']) as src:
            out[head] = src.read(1)
    return out


def _assert_class_maps_equal(
    expected: dict[str, numpy.ndarray],
    actual: dict[str, numpy.ndarray],
) -> None:
    '''Assert identical head sets and pixel-exact class predictions.'''
    assert set(expected.keys()) == set(actual.keys())
    for head, arr in expected.items():
        assert numpy.array_equal(arr, actual[head])


def _assert_geotiff_and_record_contracts(
    scene: dict[str, typing.Any],
    record: dict[str, typing.Any],
    cls_maps: dict[str, numpy.ndarray],
) -> None:
    '''Verify AC-1 geometry/nodata, sidecar bounds, previews, and SHA-256.'''
    assert record['schema_id'] == artifacts.PREDICTION_RECORD_SCHEMA_ID
    assert record['status'] == 'COMPLETED'
    assert set(cls_maps.keys()) == {'landcover', 'canopy'}
    invalid = scene['expected_invalid']

    for head, entry in record['output']['heads'].items():
        cls_fp = pathlib.Path(entry['class_map'])
        assert (
            artifacts.Controller.get_sha256(cls_fp)
            == entry['class_map_sha256']
        )
        with rasterio.open(cls_fp) as src:
            assert (src.width, src.height) == (scene['width'], scene['height'])
            assert src.crs == scene['crs']
            assert src.transform == scene['transform']
            assert src.nodata == 255
        arr = cls_maps[head]
        assert bool((arr[invalid] == 255).all())
        assert bool((arr[~invalid] >= 1).all())

        conf_fp = pathlib.Path(entry['confidence_map'])
        ent_fp = pathlib.Path(entry['entropy_map'])
        preview_fp = pathlib.Path(entry['preview_plot'])
        assert conf_fp.is_file() and ent_fp.is_file() and preview_fp.is_file()
        assert (
            artifacts.Controller.get_sha256(conf_fp)
            == entry['confidence_map_sha256']
        )
        assert (
            artifacts.Controller.get_sha256(ent_fp)
            == entry['entropy_map_sha256']
        )
        with rasterio.open(conf_fp) as src:
            conf = src.read(1)
        with rasterio.open(ent_fp) as src:
            ent = src.read(1)
        assert bool(numpy.isnan(conf[invalid]).all())
        assert bool(numpy.isnan(ent[invalid]).all())
        assert float(conf[~invalid].min()) >= 0.0
        assert float(conf[~invalid].max()) <= 1.0001
        assert float(ent[~invalid].min()) >= -0.0001
        assert float(ent[~invalid].max()) <= 1.0001


def _assert_baseline_and_mlflow_parity(
    tmp_path: pathlib.Path,
    *,
    scene: dict[str, typing.Any],
    entry_id: str,
    pyfunc_uri: str,
    expected_cls: dict[str, numpy.ndarray],
) -> None:
    '''Assert baseline and standalone MLflow predictions match checkpoint.'''
    rec_base, cls_base = _run_baseline_predict(scene, entry_id=entry_id)
    assert rec_base['model_source'] == 'baseline'
    _assert_class_maps_equal(expected_cls, cls_base)

    # AC-4: MLflow pyfunc v0.2.0 runs with no data_preparation root at all.
    rec_mlf, cls_mlf = _run_mlflow_predict_standalone(
        tmp_path,
        scene=scene,
        model_uri=pyfunc_uri,
    )
    assert rec_mlf['model_source'] == 'mlflow'
    assert rec_mlf['lineage']['stats_source'] == 'mlflow_model_meta'
    _assert_class_maps_equal(expected_cls, cls_mlf)


def _assert_transformer_baseline_and_head_subset(
    tmp_path: pathlib.Path,
    *,
    scene: dict[str, typing.Any],
    art: artifacts.ArtifactPaths,
    prepared_schema: typing.Mapping[str, typing.Any],
) -> None:
    '''Assert transformer baseline interpolates pos_embed and subsets.'''
    trans_ckpt, trans_cfg, _ = _save_micro_checkpoint(
        tmp_path,
        exp_root=scene['exp_root'],
        prepared_schema=prepared_schema,
        bottleneck='transformer',
    )
    trans_entry = _register_baseline_entry(
        art=art,
        train_cfg=trans_cfg,
        ckpt_fp=trans_ckpt,
        entry_id='unet_trans_e2e_v1',
        baseline_name='unet_trans_e2e',
    )
    builder = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_scratch(scene['scratch_dir'])
        .set_input(scene['raster_fp'], valid_mask=scene['mask_fp'])
        .set_model(
            model_source='baseline',
            baseline_entry_id=trans_entry,
            device='cpu',
        )
        .set_tiling(
            patch_size=32,
            overlap=8,
            blend_mode='hann',
            batch_size=1,
            use_amp=False,
        )
        .set_outputs(
            heads=['landcover'],
            class_index_offset=1,
            nodata_value=255,
        )
    )
    record = api.run(builder.running_root_config)
    assert set(record['output']['heads'].keys()) == {'landcover'}
    cls_maps = _read_head_class_maps(record)
    assert cls_maps['landcover'].shape == (scene['height'], scene['width'])


def _assert_preflight_rejections(
    tmp_path: pathlib.Path,
    *,
    scene: dict[str, typing.Any],
    ckpt_fp: pathlib.Path,
) -> None:
    '''Verify AC-6 fail-fast rejections for bad raster, bands, overlap.'''
    missing_raster = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_input(tmp_path / 'does_not_exist.tif')
        .set_model(model_source='checkpoint', checkpoint=ckpt_fp)
    )
    assert not missing_raster.preflight(strict=False).is_ready

    bad_bands = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_input(scene['raster_fp'], band_order=['red', 'nir'])
        .set_model(model_source='checkpoint', checkpoint=ckpt_fp)
    )
    assert not bad_bands.preflight(strict=False).is_ready

    wrong_len_bands = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_input(scene['raster_fp'], band_order=['red', 'green'])
        .set_model(model_source='checkpoint', checkpoint=ckpt_fp)
    )
    assert not wrong_len_bands.preflight(strict=False).is_ready

    bad_overlap = (
        api.ModelPredictConfigurator.from_experiment_root(scene['exp_root'])
        .set_input(scene['raster_fp'])
        .set_model(model_source='checkpoint', checkpoint=ckpt_fp)
        .set_tiling(patch_size=16, overlap=16)
    )
    with pytest.raises(configs.ConfigValidationError):
        _ = bad_overlap.running_root_config

    no_stats_root = tmp_path / 'no_stats_exp'
    no_stats_root.mkdir()
    missing_stats = (
        api.ModelPredictConfigurator.from_experiment_root(no_stats_root)
        .set_input(scene['raster_fp'])
        .set_model(model_source='checkpoint', checkpoint=ckpt_fp)
    )
    assert not missing_stats.preflight(strict=False).is_ready
