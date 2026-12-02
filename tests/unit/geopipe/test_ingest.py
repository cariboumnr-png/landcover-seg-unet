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

'''Boundary unit tests for `landseg.geopipe.ingest` pipelines and builders.'''

# standard imports
import dataclasses
import json
import pathlib
# third-party imports
import numpy
import pytest
import rasterio
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.geopipe.contracts as contracts
import landseg.geopipe.core as geo_core
import landseg.geopipe.grid as grid_pkg
import landseg.geopipe.ingest as ingest_pkg
import landseg.geopipe.ingest.blocks as blocks_pkg
import landseg.geopipe.ingest.blocks.assembler as assembler_pkg
import landseg.geopipe.ingest.blocks.mapper as mapper_pkg
import landseg.geopipe.ingest.domains as domains_pkg
import landseg.geopipe.rasters as rasters
import landseg.runtime as runtime


def _sync_parallel_run(_self, jobs, desc=None):
    '''Execute executor jobs synchronously to avoid sandbox process pools.'''
    _ = desc
    return [fn(*args, **kwargs) for fn, args, kwargs in jobs]


# ----- ingestion context & pending batch tests
def test_build_ingestion_context_and_pending_batches(tmp_path):
    '''
    Given: World grid artifact, harmonization manifest, and report.
    When: Resolving pending batches and calling `build_ingestion_context`.
    Then: Return pending records and populate `IngestionContext` fields.
    '''
    spec = geo_core.GridSpec(
        crs='EPSG:32617',
        origin=(0.0, 1000.0),
        pixel_size=(10.0, 10.0),
        tile_size=(8, 8),
        tile_stride=(4, 4),
        grid_extent=(160.0, 160.0),
    )
    layout = geo_core.GridLayout(spec)
    grid_fp = tmp_path / 'grid.json'
    artifacts.Controller[geo_core.GridPayload](grid_fp).persist(
        layout.to_payload()
    )

    harm_dir = tmp_path / 'harmonized'
    run_dir = harm_dir / 'run_0001'
    run_dir.mkdir(parents=True)
    report: contracts.HarmonizationReportSchema = {
        'run_uid': 'uid_test_0001',
        'run_id': 'run_0001',
        'timestamp': '2026-09-18T00:00:00Z',
        'fingerprint': 'hash_test_0001',
        'status': 'SUCCESS',
        'provenance': {},
        'harmonized_sources': {},
        'finalized_rasters': {
            'features': '/final/features.vrt',
            'labels': '/final/labels.vrt',
            'domain_landcover': '/final/domain_lc.tif',
        },
        'valid_mask_raster': '/final/valid_pixel_mask.vrt',
        'grid_id': layout.gid,
        'grid_fpath': str(grid_fp),
    }
    artifacts.Controller[contracts.HarmonizationReportSchema](
        run_dir / 'report.json'
    ).persist(report)

    harm_paths = artifacts.HarmonizationPaths.from_root(harm_dir)
    manifest_rec: contracts.HarmonizationRunRecord = {
        'run_uid': 'uid_test_0001',
        'run_id': 'run_0001',
        'run_folder': str(run_dir),
        'source_dataset_manifest': '/fake/manifest.json',
        'status': 'SUCCESS',
        'timestamp': '2026-09-18T00:00:00Z',
        'fingerprint': 'hash_test_0001',
    }
    artifacts.Controller[dict](harm_paths.runs_manifest).persist({
        'uid_test_0001': manifest_rec,
    })

    ing_paths = artifacts.IngestionPaths.allocate_run(tmp_path / 'ingested')
    ing_paths.init_pipeline_folders()
    pending = ingest_pkg.resolve_pending_ingestion_batches(
        harm_paths.runs_manifest,
        ing_paths.runs_manifest,
    )
    assert len(pending) == 1 and pending[0]['run_uid'] == 'uid_test_0001'

    ctx = ingest_pkg.build_ingestion_context(harm_paths, manifest_rec)
    assert ctx.grid.gid == layout.gid
    assert ctx.features == pathlib.Path('/final/features.vrt')
    assert ctx.labels == pathlib.Path('/final/labels.vrt')
    assert ctx.domains == {'domain_landcover': pathlib.Path('/final/domain_lc.tif')}
    assert ctx.has_data is True


# ----- raster-to-grid mapping & alignment tests
def test_validate_raster_alignment_and_map_rasters(
    dummy_geotiff_factory,
    tmp_path,
):
    '''
    Given: Matching and CRS-mismatched GeoTIFFs against a world grid.
    When: Calling `validate_raster_alignment` and `map_rasters_to_grid`.
    Then: Validate CRS alignment, reject mismatches, cache mapped windows.
    '''
    img_fp = dummy_geotiff_factory(
        filename='img.tif',
        width=32,
        height=32,
        crs='EPSG:32617',
    )
    lbl_fp = dummy_geotiff_factory(
        filename='lbl.tif',
        width=32,
        height=32,
        crs='EPSG:32617',
    )
    bad_fp = dummy_geotiff_factory(
        filename='bad.tif',
        width=32,
        height=32,
        crs='EPSG:32618',
    )
    wg_cfg = dataclasses.replace(
        configs.RootConfig().data.world_grid,
        mode='ref',
        ref_fpath=str(img_fp),
        tile_size=(16, 16),
        tile_stride=(8, 8),
        output_dpath=str(tmp_path / 'grids'),
    )
    _, _, world_grid = grid_pkg.prepare_world_grid(wg_cfg)

    with rasters.read_rasters(img_fp, lbl_fp) as (img, lbl):
        pixel_size, bbox = mapper_pkg.validate_raster_alignment(
            world_grid,
            img,
            lbl,
        )
        assert len(pixel_size) == 2 and bbox.left < bbox.right

    with rasters.read_raster(bad_fp) as bad_img:
        with pytest.raises(ValueError, match='!= world CRS'):
            mapper_pkg.validate_raster_alignment(world_grid, bad_img)

    with pytest.raises(ValueError, match='valid image raster is required'):
        mapper_pkg.validate_raster_alignment(world_grid, None)

    ing_paths = artifacts.IngestionPaths.allocate_run(tmp_path / 'ing')
    ing_paths.init_pipeline_folders()
    mapped = mapper_pkg.map_rasters_to_grid(
        world_grid=world_grid,
        image_path=img_fp,
        label_path=lbl_fp,
        mapped_windows_path=ing_paths.windows,
        policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
    )
    assert len(mapped.image) > 0 and mapped.label is not None


# ----- block assembler & spectral/topographic feature engineering tests
def test_build_data_block_spectral_topo_and_tags(dummy_geotiff_factory):
    '''
    Given: Multi-band image/label arrays, DEM padding, and GeoTIFF metadata.
    When: Calling `build_data_block`, `RasterReadContext`, and `read_schemes`.
    Then: Append spectral/topo channels and parse embedded raster tags.
    '''
    img = numpy.ones((7, 32, 32), dtype=numpy.float32)
    img[2] = 10.0  # red
    img[5] = 20.0  # nir
    dem_pad = numpy.ones((48, 48), dtype=numpy.float32)
    lbl = numpy.repeat([1, 2], 512).reshape((1, 32, 32)).astype(numpy.uint8)
    raw = assembler_pkg.RasterReadOutput(
        image_array=img,
        image_nodata=numpy.nan,
        image_band_map={
            'blue': 0,
            'green': 1,
            'red': 2,
            'nir': 5,
            'dem': 6,
        },
        image_padded_dem=dem_pad,
        label_array=lbl,
        label_nodata=255,
        label_specs={
            'base': {
                'num_cls': 2,
                'ignore_cls': (255,),
                'class_name': {'1': 'WAT', '2': 'FOR'},
                'index_base': 1,
            },
        },
    )
    block = assembler_pkg.build_data_block(
        'b0',
        raw,
        add_spectral=['ndvi'],
        add_topo=['slope', 'aspect', 'tpi'],
    )
    assert block.data.image.shape == (12, 32, 32)
    assert block.manifest['has_label'] is True

    lbl_fp = dummy_geotiff_factory(
        filename='lbl_tags.tif',
        width=16,
        height=16,
        bands=1,
    )
    with rasterio.open(lbl_fp, 'r+') as src:
        src.set_band_description(1, 'landcover')
        src.update_tags(
            num_cls='2',
            ignore_cls='[255]',
            index_base='1',
            schemes="{'s2': {'rgb': ['blue', 'green', 'red']}}",
        )
    ctx = assembler_pkg.RasterReadContext.from_rasters(lbl_fp, lbl_fp)
    assert ctx.label_specs is not None
    assert ctx.label_specs['landcover']['num_cls'] == 2
    assert assembler_pkg.read_schemes(lbl_fp)['s2']['rgb'] == [
        'blue',
        'green',
        'red',
    ]


# ----- block building & collision policy tests
def test_build_blocks_direct(tmp_path, dummy_geotiff_factory, monkeypatch):
    '''
    Given: Mapped image/label windows and synchronous executor patch.
    When: Calling `assembler.build_blocks`.
    Then: Materialize valid `.npz` blocks on disk and report counts.
    '''
    monkeypatch.setattr(runtime.ParallelExecutor, 'run', _sync_parallel_run)
    img_fp, lbl_fp, grid_layout, paths = _setup_ingest_workspace(
        tmp_path,
        dummy_geotiff_factory,
    )
    mapped = mapper_pkg.map_rasters_to_grid(
        world_grid=grid_layout,
        image_path=img_fp,
        label_path=lbl_fp,
        mapped_windows_path=paths.windows,
        policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
    )
    with rasters.read_raster(img_fp) as img_ds:
        band_map = rasters.get_info(img_ds).band_map
    inputs = assembler_pkg.BlockBuildingInputs(
        image_fpath=img_fp,
        image_windows=mapped.image,
        label_fpath=lbl_fp,
        label_windows=mapped.label,
        expected_block_size=(32, 32),
        image_band_map=band_map,
        label_specs={
            'land_cover': {
                'num_cls': 2,
                'ignore_cls': (255,),
                'index_base': 1,
            },
        },
    )
    out_dir = tmp_path / 'direct_blocks'
    out_dir.mkdir()
    direct_out = assembler_pkg.build_blocks(
        inputs=inputs,
        config=assembler_pkg.BlockBuildingConfig(
            dem_pad_px=2,
            ignore_index=255,
            add_spectral=None,
            add_topo=None,
            artifacts_policy=artifacts.LifecyclePolicy.REBUILD,
            collision_policy='skip',
        ),
        output_dir=out_dir,
    )
    assert len(direct_out.coords_created) > 0


def test_run_blocks_building_collision_policies(
    tmp_path,
    dummy_geotiff_factory,
    monkeypatch,
):
    '''
    Given: Overlapping ingestion batches and synchronous executor patch.
    When: Running `run_blocks_building` with `skip`, `overwrite`, `error`.
    Then: Preserve or overwrite lineage accordingly and reject collisions.
    '''
    monkeypatch.setattr(runtime.ParallelExecutor, 'run', _sync_parallel_run)
    workspace = _setup_ingest_workspace(tmp_path, dummy_geotiff_factory)
    paths = workspace[3]
    for idx, (run_id, policy) in enumerate(
        [('run_0001', 'skip'), ('run_0002', 'skip'), ('run_0003', 'overwrite')],
        start=1,
    ):
        _run_blocks_step(tmp_path, workspace, idx, run_id, policy)
        cat = json.loads(paths.data_blocks.catalog.read_text(encoding='utf-8'))
        first = next(iter(cat.values()))
        assert first['ingest_run_id'] == (
            'run_0001' if policy == 'skip' else 'run_0003'
        )

    with pytest.raises(artifacts.ArtifactError, match='Intra-pool block'):
        _run_blocks_step(tmp_path, workspace, 4, 'run_0004', 'error')


def _run_blocks_step(tmp_path, workspace, idx, run_id, policy):
    '''Run a single `run_blocks_building` invocation under `policy`.'''
    img_fp, lbl_fp, grid_layout, paths = workspace
    logger = ingest_pkg.IngestionLogger(
        name=f'log_{idx}',
        log_file=tmp_path / f'r{idx}.json',
        enable_file_log=False,
    )
    logger.init_summary(run_id=run_id)
    cfg = blocks_pkg.BlockBuildingConfig(
        dem_pad_px=4,
        ignore_index=255,
        add_spectral=None,
        add_topo=None,
        artifacts_policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
        collision_policy=policy,
    )
    cxt = blocks_pkg.BlockPipelineRuntimeContext(
        world_grid=grid_layout,
        block_artifact_paths=paths.data_blocks,
        block_windowns_artifact_fapth=paths.windows,
        collisions_artifacts_fpath=tmp_path / f'col_{idx}.json',
        harmonize_run_id=f'harm_000{idx}',
        ingest_run_id=run_id,
    )
    blocks_pkg.run_blocks_building(img_fp, lbl_fp, cfg, cxt, logger=logger)


# ----- domain map preparation lifecycle tests
def test_prepare_domain_maps_lifecycle(
    tmp_path,
    dummy_geotiff_factory,
    monkeypatch,
):
    '''
    Given: Categorical domain raster aligned to a world grid.
    When: Running `domains.prepare_domain_maps`.
    Then: Persist domain `.json` and tiles `.npz` containing all 4 tiles.
    '''
    monkeypatch.setattr(runtime.ParallelExecutor, 'run', _sync_parallel_run)
    tf = rasters.Affine(1.0, 0.0, 0.5, 0.0, -1.0, 0.5)
    dom_fp = dummy_geotiff_factory(
        filename='eco_domain.tif',
        width=16,
        height=16,
        bands=1,
        transform=tf,
        dtype=numpy.int16,
    )
    with rasterio.open(dom_fp, 'r+') as dst:
        arr = dst.read(1)
        arr[...] = 1
        arr[:4, :4] = 2
        dst.update_tags(index_base=1)
        dst.write(arr, 1)
        crs = dst.crs.to_string()

    world_grid = geo_core.GridLayout(geo_core.GridSpec(
        crs=crs,
        origin=(0.5, 0.5),
        pixel_size=(1.0, 1.0),
        tile_size=(8, 8),
        tile_stride=(8, 8),
        grid_extent=(16.0, 16.0),
    ))
    dom_cfg = domains_pkg.DomainBuildingConfig(
        input_fpath=dom_fp,
        domain_fpath=tmp_path / 'eco_domain.json',
        tiles_fpath=tmp_path / 'eco_tiles.npz',
        valid_threshold=0.5,
        target_variance=0.9,
    )
    logger = ingest_pkg.IngestionLogger(
        name='dom_log',
        log_file=tmp_path / 'dom_rep.json',
        enable_file_log=False,
    )
    logger.init_summary(run_id='run_0001')

    domains_pkg.prepare_domain_maps(
        world_grid,
        [dom_cfg],
        policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
        logger=logger,
    )
    assert dom_cfg.domain_fpath.is_file() and dom_cfg.tiles_fpath.is_file()
    payload = artifacts.Controller[geo_core.DomainPayload](
        dom_cfg.domain_fpath
    ).fetch()
    restored = geo_core.DomainTileMap.from_payload(payload)
    assert len(restored) == 4


# ----- internal helpers
def _setup_ingest_workspace(tmp_path, dummy_geotiff_factory):
    '''Create tiny aligned multi-band rasters, grid layout, and paths.'''
    img = dummy_geotiff_factory(
        filename='comp_4band.tif',
        width=32,
        height=32,
        bands=4,
        crs='EPSG:3161',
        dtype=numpy.float32,
    )
    lbl = dummy_geotiff_factory(
        filename='label.tif',
        width=32,
        height=32,
        bands=1,
        crs='EPSG:3161',
        dtype=numpy.uint8,
    )
    with rasterio.open(lbl, 'r+') as dst:
        dst.set_band_description(1, 'land_cover')
        dst.update_tags(1, num_cls=2, ignore_cls='[255]', index_base=1)
        dst.write(numpy.ones((1, 32, 32), dtype=numpy.uint8))

    wg_cfg = dataclasses.replace(
        configs.RootConfig().data.world_grid,
        mode='ref',
        ref_fpath=str(img),
        tile_size=(32, 32),
        tile_stride=(16, 16),
        output_dpath=str(tmp_path / 'grids'),
    )
    _, _, world_grid = grid_pkg.prepare_world_grid(wg_cfg)
    paths = artifacts.IngestionPaths.allocate_run(tmp_path / 'ingested')
    paths.init_pipeline_folders()
    return img, lbl, world_grid, paths
