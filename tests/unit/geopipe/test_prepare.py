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

'''Boundary unit tests for `landseg.geopipe.prepare`, stages, and overfit.'''

# standard imports
import dataclasses
import json
import pathlib
import types
import typing
# third-party imports
import numpy
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.geopipe as geopipe
import landseg.geopipe.core as geo_core
import landseg.geopipe.grid as grid_pkg
import landseg.geopipe.harmonize as harm_pkg
import landseg.geopipe.ingest as ingest_pkg
import landseg.geopipe.ingest.blocks.assembler as assembler_pkg
import landseg.geopipe.ingest.blocks.mapper as mapper_pkg
import landseg.geopipe.prepare as prep_pkg
import landseg.geopipe.prepare.dataset as dataset_pkg
import landseg.geopipe.prepare.materialize as materialize_pkg
import landseg.geopipe.prepare.partition as partition_pkg
import landseg.runtime as runtime


def _sync_parallel_run(_self, jobs, desc=None):
    '''Execute executor jobs synchronously to avoid sandbox process pools.'''
    _ = desc
    return [fn(*args, **kwargs) for fn, args, kwargs in jobs]


# ----- dataset semantics & DatasetView boundary tests
def test_prepare_semantics_and_build_dataset_view(tmp_path):
    '''
    Given: Valid ingestion `DataSchema` and multi-block `DataCatalog`.
    When: Validating semantics and calling `build_dataset_view`.
    Then: Resolve selected bands/heads, filter thresholds, reject bad specs.
    '''
    schema = _make_ingestion_schema()
    feats, targets, focal = prep_pkg.validators.dataset_semantics(
        schema,
        features={'sentinel2': 'rgb'},
        focal_target='landcover',
    )
    assert feats.names == ('blue', 'green', 'red')
    assert feats.indices == (0, 1, 2)
    assert 'landcover' in targets.head_names and focal == 'landcover'

    with pytest.raises(KeyError):
        prep_pkg.validators.dataset_semantics(
            schema,
            features={'sentinel2': 'unknown_scheme'},
        )

    catalog, _ = _write_raw_blocks_and_catalog(tmp_path)
    inputs = dataset_pkg.DataBlocksManifestInputs(schema=schema, catalog=catalog)
    view_full = dataset_pkg.build_dataset_view(
        inputs,
        dataset_pkg.DatasetViewConfig(
            focal_head='landcover',
            features=['blue', 'green'],
        ),
    )
    assert len(view_full.manifest.valid_blocks) == 4
    assert view_full.features.indices == (0, 1)

    view_filtered = dataset_pkg.build_dataset_view(
        inputs,
        dataset_pkg.DatasetViewConfig(
            focal_head='landcover',
            head_pxs_thres={'landcover': 0.8},
        ),
    )
    # Two blocks have valid_px_ratio 0.9 >= 0.8, two have 0.5 < 0.8.
    assert len(view_filtered.manifest.valid_blocks) == 2


# ----- partition & materialization pipeline tests
def test_run_datablocks_partition_and_materialize_pipeline(
    tmp_path,
    monkeypatch,
):
    '''
    Given: Populated raw blocks, `DataCatalog`, and `PreparationPaths`.
    When: Running `run_datablocks_partition` then `run_materialize_blocks`.
    Then: Partition into train/val/test, compute stats, normalize blocks,
        and persist `schema.json` with ingestion provenance.
    '''
    monkeypatch.setattr(runtime.ParallelExecutor, 'run', _sync_parallel_run)
    ing_root = tmp_path / 'ingested'
    catalog, ing_schema_fp = _write_raw_blocks_and_catalog(ing_root)
    schema = _make_ingestion_schema()
    ds_view = dataset_pkg.build_dataset_view(
        dataset_pkg.DataBlocksManifestInputs(schema=schema, catalog=catalog),
        dataset_pkg.DatasetViewConfig(
            focal_head='landcover',
            features=['blue', 'green'],
        ),
    )

    prep_paths = artifacts.PreparationPaths(tmp_path / 'prepared')
    prep_paths.init_pipeline_folders()
    logger = prep_pkg.PreparationLogger(
        name='prep_pipe',
        log_file=prep_paths.report,
        enable_file_log=False,
    )
    logger.init_summary(run_id='run_0001')

    part_cfg = partition_pkg.PartitionConfig(
        val_test_ratios=(0.25, 0.25),
        block_spec=(4, 4, 4, 4),
        aoi=partition_pkg.AOIConfig(),
    )
    partition_pkg.run_datablocks_partition(
        ds_view,
        prep_paths,
        part_cfg,
        policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
        logger=logger,
    )
    src_splits = artifacts.Controller[dict](
        prep_paths.splits_source_blocks
    ).fetch()
    assert src_splits['train'] and src_splits['val'] and src_splits['test']

    materialize_pkg.run_materialize_blocks(
        prep_paths,
        ds_view,
        ing_schema_fp,
        policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
        logger=logger,
    )
    logger.close()

    assert prep_paths.image_stats.is_file()
    assert prep_paths.label_stats.is_file()
    prep_schema = json.loads(prep_paths.schema.read_text(encoding='utf-8'))
    expected_ing_schema = str(ing_schema_fp.resolve())
    assert prep_schema['artifacts']['ingestion_schema'] == expected_ing_schema
    specs = geopipe.build_dataspec(prep_paths, mode='default')
    assert specs.splits.train


# ----- diagnostic overfit dataspec builder tests
def test_build_overfit_dataspec_cached_and_created(tmp_path, monkeypatch):
    '''
    Given: A cached diagnostic `.npz` block with knowledge matrix, plus
        an empty overfit path with stubbed ingestion inputs.
    When: Calling `geopipe.build_overfit_dataspec`.
    Then: Reuse cached block/knowledge or create and normalize a new one.
    '''
    save_cached = tmp_path / 'overfit_cached'
    save_cached.mkdir()
    blk = _make_datablock('row_0000_col_0000')
    blk_fp = save_cached / 'test_row_0000_col_0000.npz'
    blk.save(blk_fp)

    kroot = tmp_path / 'knowledge'
    kroot.mkdir()
    kp = artifacts.KnowledgePaths(root=kroot)
    artifacts.Controller[torch.Tensor](
        kp.similarity_matrix_fpath('demo_profile')
    ).persist(torch.eye(2))
    monkeypatch.setattr(
        'landseg.knowledge.validate_specs',
        lambda profile, _m, num_cls, knowledge_root=None: {
            'profile': profile,
            'verified_classes': num_cls,
            'knowledge_root': str(knowledge_root),
        },
    )

    specs = geopipe.build_overfit_dataspec(
        save_dpath=save_cached,
        harmonization_paths=artifacts.HarmonizationPaths(tmp_path / 'harm'),
        ingestion_paths=artifacts.IngestionPaths(tmp_path / 'ing'),
        knowledge_root=kroot,
    )
    assert specs.name == 'overfit_single_block'
    assert specs.heads.class_counts == {'landcover': [1, 1]}
    assert torch.equal(
        specs.heads.similarity_matrices['landcover'],
        torch.eye(2),
    )

    # Empty folder builds and normalizes a fallback block when strict fails.
    save_new = tmp_path / 'overfit_new'
    monkeypatch.setattr(
        ingest_pkg,
        'resolve_pending_ingestion_batches',
        lambda *_a, **_kw: [{'run_uid': 'u1', 'run_id': 'run_0001'}],
    )
    monkeypatch.setattr(
        ingest_pkg,
        'build_ingestion_context',
        lambda *_a, **_kw: types.SimpleNamespace(
            has_data=True,
            grid=object(),
            features=tmp_path / 'f.vrt',
            labels=tmp_path / 'l.vrt',
        ),
    )
    monkeypatch.setattr(
        mapper_pkg,
        'map_rasters_to_grid',
        lambda *_a, **_kw: types.SimpleNamespace(
            image={(0, 0): 'win_0'},
            label={(0, 0): 'lbl_0'},
        ),
    )
    monkeypatch.setattr(
        assembler_pkg.RasterReadContext,
        'from_rasters',
        lambda *_a, **_kw: types.SimpleNamespace(label_specs={'landcover': object()}),
    )
    monkeypatch.setattr(
        assembler_pkg,
        'read_block_raster_data',
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(
        assembler_pkg,
        'build_data_block',
        lambda name, _d: _make_datablock(name, counts={'landcover': [16, 0]}),
    )
    new_specs = geopipe.build_overfit_dataspec(
        save_dpath=save_new,
        harmonization_paths=artifacts.HarmonizationPaths(tmp_path / 'harm2'),
        ingestion_paths=artifacts.IngestionPaths(tmp_path / 'ing2'),
    )
    assert new_specs.splits.train


# ----- top-level stage runner facade tests
def test_geopipe_stage_runners_success_and_failure(tmp_path, monkeypatch):
    '''
    Given: Artifact path managers and root stage configs.
    When: Running `run_{world_grid,data_harmonization,data_ingestion,
        data_preparation}_stage` cleanly and under errors.
    Then: Persist `SUCCESS` and `FAILED` structured stage reports.
    '''
    root_cfg = configs.RootConfig()

    grid_paths = artifacts.WorldGridPaths(tmp_path / 'world_grids')
    grid_paths.init_pipeline_folders()
    mock_grid = geo_core.GridLayout(geo_core.GridSpec(
        crs='EPSG:3161',
        origin=(0.0, 5120.0),
        pixel_size=(20.0, 20.0),
        tile_size=(128, 128),
        tile_stride=(128, 128),
        grid_extent=(5120.0, 5120.0),
    ))
    monkeypatch.setattr(
        grid_pkg,
        'prepare_world_grid',
        lambda _c: (False, tmp_path / 'grid.json', mock_grid),
    )
    geopipe.run_world_grid_stage(root_cfg.data.world_grid, grid_paths)
    grid_rep = artifacts.Controller[dict](grid_paths.report).fetch()
    assert grid_rep['status'] == 'SUCCESS'

    harm_paths = artifacts.HarmonizationPaths.allocate_run(tmp_path / 'harm')
    harm_paths.init_pipeline_folders()
    manifest_fp = tmp_path / 'manifest.json'
    manifest_fp.write_text('[]', encoding='utf-8')
    harm_cfg = dataclasses.replace(
        root_cfg.data.harmonization,
        dataset_manifest=str(manifest_fp),
    )
    monkeypatch.setattr(
        harm_pkg,
        'build_harmonization_context',
        lambda *_a, **_kw: types.SimpleNamespace(collided_run_uid=None),
    )
    monkeypatch.setattr(
        harm_pkg,
        'run_data_harmonization',
        lambda *_a, **_kw: None,
    )
    geopipe.run_data_harmonization_stage(harm_cfg, harm_paths, grid_paths.report)
    harm_rep = artifacts.Controller[dict](harm_paths.report).fetch()
    assert harm_rep['status'] == 'SUCCESS'

    ing_paths = artifacts.IngestionPaths.allocate_run(tmp_path / 'ing')
    ing_paths.init_pipeline_folders()
    monkeypatch.setattr(
        ingest_pkg,
        'resolve_pending_ingestion_batches',
        lambda *_a, **_kw: [],
    )
    with pytest.raises(artifacts.ArtifactError, match='No pending harmonization'):
        geopipe.run_data_ingestion_stage(
            root_cfg.data.ingestion,
            harm_paths,
            ing_paths,
        )
    ing_rep = artifacts.Controller[dict](ing_paths.report).fetch()
    assert ing_rep['status'] == 'FAILED'

    prep_paths = artifacts.PreparationPaths(tmp_path / 'prep')
    prep_paths.init_pipeline_folders()
    monkeypatch.setattr(
        prep_pkg,
        'build_preparation_context',
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(
        prep_pkg,
        'run_data_preparation',
        lambda *_a, **_kw: None,
    )
    geopipe.run_data_preparation_stage(
        root_cfg.data.preparation,
        ing_paths,
        prep_paths,
    )
    prep_rep = artifacts.Controller[dict](prep_paths.report).fetch()
    assert prep_rep['status'] == 'SUCCESS'


def test_build_inference_dataspec_and_prediction_validators(
    tmp_path,
    dummy_geotiff_factory,
):
    '''
    Given: A prepared schema dict and aligned/mismatched GeoTIFFs.
    When: Calling `build_inference_dataspec`, `validate_prediction_input`,
        and `validate_prediction_schema`.
    Then: Build minimal `test_only` `DataSpecs` and validate raster/schema.
    '''
    prepared = {
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0, 'blue': 1},
        'image_stats': {
            'band_0': {'current_mean': 1.0, 'std': 1.0},
            'band_1': {'current_mean': 2.0, 'std': 1.0},
        },
        'label_stats': {'original': [5], 'child': [2, 3], 'parent': [4, 1]},
        'heads': {
            'head_names': ['parent', 'child'],
            'head_parent': {'parent': None, 'child': 'parent'},
            'head_parent_cls': {'parent': None, 'child': 1},
        },
    }
    specs = geopipe.build_inference_dataspec(
        prepared,
        patch_size=16,
        name='pred_unit',
    )
    assert specs.mode == 'test_only'
    assert specs.name == 'pred_unit'
    assert list(specs.heads.class_counts.keys()) == ['parent', 'child']
    assert specs.heads.head_parent == {'parent': None, 'child': 'parent'}
    assert specs.heads.head_parent_cls == {'parent': None, 'child': 1}
    assert specs.meta.image_specs.band_map == {'red': 0, 'blue': 1}

    raster_fp = dummy_geotiff_factory(
        filename='pred_in.tif',
        width=16,
        height=16,
        bands=2,
        crs='EPSG:32617',
        descriptions=('red', 'blue'),
    )
    mask_fp = dummy_geotiff_factory(
        filename='pred_mask.tif',
        width=16,
        height=16,
        bands=1,
        crs='EPSG:32617',
    )
    info = geopipe.validate_prediction_input(
        raster_fp,
        valid_mask_path=mask_fp,
        band_order=['blue', 'red'],
    )
    assert (info['width'], info['height'], info['count']) == (16, 16, 2)
    with pytest.raises(FileNotFoundError, match='Input raster not found'):
        geopipe.validate_prediction_input(tmp_path / 'missing.tif')

    schema_fp = tmp_path / 'prepared_schema.json'
    with pytest.raises(FileNotFoundError, match='Prepared schema file'):
        geopipe.validate_prediction_schema(schema_fp)
    artifacts.Controller[typing.Any](schema_fp).persist(prepared)
    res = geopipe.validate_prediction_schema(
        schema_fp,
        input_raster=raster_fp,
    )
    assert res['num_bands'] == 2


# ----- internal helpers
def _make_ingestion_schema() -> geo_core.DataSchema:
    '''Return a minimal valid ingestion `DataSchema` mapping.'''
    return {
        'schema_id': 'data_schema/v0.1.0',
        'dataset': {
            'name': 'demo',
            'last_updated': '',
            'dataprep_commit': '',
            'mapped_grids': ['grid_1'],
            'block_identity': 'grid_1|x',
            'data_source': {
                'image_paths': ['/v/i.tif'],
                'label_paths': ['/v/l.tif'],
            },
            'image_schemes': {'sentinel2': {'rgb': ['blue', 'green', 'red']}},
            'label_schemes': {},
        },
        'io_conventions': {
            'block_format': 'npz',
            'ignore_index': 255,
            'shapes': {
                'image_order': 'C,H,W',
                'label_order': 'L,H,W',
            },
            'dtypes': {
                'image': 'float32',
                'label': 'uint8',
            },
            'image_band_map': {
                'blue': 0,
                'green': 1,
                'red': 2,
                'nir': 3,
            },
            'label_band_map': {'landcover': 0},
        },
        'tensor_shapes': {
            'image': {
                'order': 'C,H,W',
                'shape': [4, 4, 4],
                'C': 4,
                'H': 4,
                'W': 4,
            },
            'label': {
                'order': 'L,H,W',
                'shape': [1, 4, 4],
                'L': 1,
                'H': 4,
                'W': 4,
            },
        },
        'labels': {
            'label_num_cls': {'landcover': 2},
            'label_ignore_cls': {'landcover': [255]},
            'label_class_names': {'landcover': ['conifer', 'deciduous']},
            'label_class_color_map': None,
            'label_taxonomy': {},
        },
    }


def _make_datablock(
    name: str,
    *,
    counts: dict[str, list[int]] | None = None,
) -> geo_core.DataBlock:
    '''Create a 2-band, 4x4 in-memory `DataBlock`.'''
    img = numpy.arange(2 * 4 * 4, dtype=numpy.float32).reshape(2, 4, 4)
    lbl = numpy.ones((1, 4, 4), dtype=numpy.uint8)
    manifest: typing.Any = {
        'block_name': name,
        'has_label': True,
        'image_band_map': {'blue': 0, 'green': 1},
        'image_nodata': -9999.0,
        'label_band_map': {'landcover': 0},
        'label_nodata': 255,
        'label_ignore_index': 255,
        'label_ignore_cls': {'landcover': [255]},
        'label_num_cls': {'landcover': 2},
        'label_cls_names': {'landcover': ['conifer', 'deciduous']},
        'label_cls_clr_map': {},
        'label_taxonomy': {'landcover': {'profile': 'demo_profile'}},
        'valid_ratios': {'image': 1.0},
        'image_stats': {
            'band_0': {'count': 16, 'mean': 7.5, 'm2': 340.0},
            'band_1': {'count': 16, 'mean': 23.5, 'm2': 340.0},
        },
        'label_count': counts or {'landcover': [10, 6], 'original': [16]},
        'label_entropy': {},
    }
    return geo_core.DataBlock(
        data=geo_core.DataBlockArrays(
            image=img,
            label=lbl,
            valid_mask=numpy.ones((4, 4), dtype=bool),
        ),
        manifest=manifest,
    )


def _write_raw_blocks_and_catalog(
    root: pathlib.Path,
) -> tuple[dict[str, typing.Any], pathlib.Path]:
    '''Write 4 synthetic 4x4 raw blocks, `catalog.json`, and `schema.json`.'''
    blocks_dir = root / 'data_blocks' / 'blocks'
    blocks_dir.mkdir(parents=True, exist_ok=True)
    (root / 'domain_knowledge').mkdir(parents=True, exist_ok=True)
    catalog = geo_core.DataCatalog()
    coords_and_ratios = [
        ((0, 0), 0.9), ((0, 4), 0.9), ((4, 0), 0.5), ((4, 4), 0.5),
    ]
    for coord, ratio in coords_and_ratios:
        bname = geo_core.xy_name(coord)
        bfp = blocks_dir / f'{bname}.npz'
        _make_datablock(bname).save(bfp)
        catalog[coord] = {
            'block_name': bname,
            'file_path': str(bfp),
            'row_col': [coord[1], coord[0]],
            'valid_px_ratios': {'image': ratio, 'landcover': ratio},
            'class_count': {'landcover': [10, 6]},
            'schema_version': '1.0.0',
            'creation_time': '2026-01-01T00:00:00',
            'sha_256': 'abc',
            'aligned_grid': 'grid_1',
            'source_image': '/v/i.tif',
            'source_image_sha_256': 'x',
            'source_label': '/v/l.tif',
            'source_label_sha_256': 'y',
        }
    schema_fp = root / 'data_blocks' / 'schema.json'
    artifacts.Controller[typing.Any](schema_fp).persist(_make_ingestion_schema())
    return json.loads(catalog.to_json_payload()), schema_fp
