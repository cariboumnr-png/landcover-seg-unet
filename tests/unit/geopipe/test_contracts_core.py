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

'''Boundary tests for `landseg.geopipe` contracts, core, loggers, and spec.'''

# standard imports
import hashlib
import json
import pathlib
import shutil
import types
import typing
# third-party imports
import numpy
import pytest
import rasterio.windows
# local imports
import landseg.artifacts as artifacts
import landseg.geopipe as geopipe
import landseg.geopipe.contracts as contracts
import landseg.geopipe.core as geo_core
import landseg.geopipe.grid as grid_pkg
import landseg.geopipe.harmonize as harm_pkg
import landseg.geopipe.ingest as ingest_pkg
import landseg.geopipe.prepare as prep_pkg


# ----- core `DataBlock`, `DataCatalog`, `DomainTileMap`, `GridLayout` tests
def test_datablock_validation_and_npz_roundtrip(tmp_path):
    '''
    Given: Valid and malformed image/label/valid_mask arrays.
    When: Validating, saving to `.npz`, and reloading `DataBlock`.
    Then: Enforce array dimensions and preserve arrays and manifest.
    '''
    arrays = geo_core.DataBlockArrays(
        image=numpy.ones((4, 16, 16), dtype=numpy.float32),
        label=numpy.ones((1, 16, 16), dtype=numpy.uint8),
        valid_mask=numpy.ones((16, 16), dtype=bool),
    )
    arrays.validate()

    for bad_kw, match in (
        ({'image': numpy.ones((16, 16), dtype=numpy.float32)}, 'not of shape'),
        ({'valid_mask': numpy.ones((1, 16, 16), dtype=bool)}, 'Valid mask array'),
        ({'valid_mask': numpy.ones((8, 8), dtype=bool)}, 'mismatched H / W'),
    ):
        bad = geo_core.DataBlockArrays(**{
            'image': arrays.image,
            'label': arrays.label,
            'valid_mask': arrays.valid_mask,
            **bad_kw,
        })
        with pytest.raises(ValueError, match=match):
            bad.validate()

    manifest = geo_core.DataBlock.empty_manifest('test_block')
    manifest['has_label'] = True
    manifest['image_stats'] = {'band_0': {'count': 256, 'mean': 1.0, 'm2': 0.0}}
    block = geo_core.DataBlock(data=arrays, manifest=manifest)
    out_npz = tmp_path / 'test_block.npz'
    block.save(out_npz)

    loaded = geo_core.DataBlock.load(out_npz)
    numpy.testing.assert_array_equal(loaded.data.image, arrays.image)
    numpy.testing.assert_array_equal(loaded.data.label, arrays.label)
    assert loaded.manifest['block_name'] == 'test_block'

    with pytest.raises(ValueError, match='Output path must end with .npz'):
        block.save(tmp_path / 'bad.bin')


def test_datacatalog_domain_tile_map_gridlayout_and_coords(tmp_path):
    '''
    Given: Core `DataCatalog`, `DomainTileMap`, `GridLayout`, and coords.
    When: Serializing, deserializing, offsetting, and querying entries.
    Then: Preserve mappings, identities, window offsets, and name/xy pairs.
    '''
    entry: geo_core.DataCatalogEntry = {
        'block_name': 'row_000020_col_000010',
        'file_path': '/path/to/block.npz',
        'row_col': [20, 10],
        'valid_px_ratios': {'image': 1.0, 'label': 0.95},
        'class_count': {'landcover': [100, 200]},
        'schema_version': '1.0.0',
        'creation_time': '2026-09-16T12:00:00',
        'sha_256': 'abc123',
        'aligned_grid': 'grid_utm17n',
        'source_image': '/path/to/img.tif',
        'source_image_sha_256': 'img_hash',
        'source_label': '/path/to/lbl.tif',
        'source_label_sha_256': 'lbl_hash',
    }
    catalog = geo_core.DataCatalog.from_dict({'row_000020_col_000010': entry})
    assert (10, 20) in catalog
    payload = json.loads(catalog.to_json_payload())
    assert payload['row_000020_col_000010']['sha_256'] == 'abc123'

    tile_map = geo_core.DomainTileMap.from_dict({
        (10, 20): {'majority': 2, 'major_freq': 0.9, 'pca_feature': [0.5]},
    })
    tile_map.meta['max_index'] = 5
    tile_map.meta['pca_axes_n'] = 1
    assert tile_map.max_id == 5 and tile_map.n_pca_ax == 1
    with pytest.raises(TypeError, match='Index must be \\(x, y\\) in pixels'):
        _ = tile_map['invalid']  # type: ignore

    spec = geo_core.GridSpec(
        crs='EPSG:32617',
        origin=(500000.0, 5000000.0),
        pixel_size=(10.0, 10.0),
        tile_size=(256, 256),
        tile_stride=(128, 128),
        grid_extent=(3840.0, 3840.0),
    )
    layout = geo_core.GridLayout(spec)
    assert isinstance(layout[(0, 0)], rasterio.windows.Window)
    grid_fp = tmp_path / 'grid.json'
    artifacts.Controller[geo_core.GridPayload](grid_fp).persist(
        layout.to_payload()
    )
    restored = geo_core.GridLayout.from_fpath(grid_fp)
    assert restored.gid == layout.gid
    assert restored.block_identity == (
        'EPSG:32617|(500000.0, 5000000.0)|(10.0, -10.0)|(256, 256)'
    )
    restored.offset_from(rasterio.Affine(10.0, 0.0, 500100.0, 0.0, -10.0, 4999800.0))
    assert (restored[(0, 0)].col_off, restored[(0, 0)].row_off) == (-10, -20)

    assert geo_core.xy_name((12, 34)) == 'row_000034_col_000012'
    assert geo_core.name_xy('row_000034_col_000012') == (12, 34)


# ----- preflight validation facade tests
def test_geopipe_validation_facades(monkeypatch, tmp_path):
    '''
    Given: Stubbed subsystem validators for grid, manifest, pool, align.
    When: Calling top-level `geopipe.validate_*` facades.
    Then: Normalize structured results, handle skips, and propagate errors.
    '''
    dummy_cfg = typing.cast(typing.Any, object())
    monkeypatch.setattr(
        'landseg.geopipe.grid.validators.grid_specs',
        lambda _cfg: types.SimpleNamespace(
            as_dict=lambda: {'crs': 'EPSG:3161', 'tile_size': (256, 256)},
        ),
    )
    assert geopipe.validate_grid_specs(dummy_cfg)['crs'] == 'EPSG:3161'

    fake_grid = geo_core.GridLayout(geo_core.GridSpec(
        crs='EPSG:3161',
        origin=(0.0, 100.0),
        pixel_size=(10.0, 10.0),
        tile_size=(8, 8),
        tile_stride=(8, 8),
        grid_extent=(80.0, 80.0),
    ))
    monkeypatch.setattr(
        'landseg.geopipe.harmonize.validators.grid_reference',
        lambda _fp: (fake_grid, fake_grid.gid, tmp_path / 'grid.json'),
    )
    grid_ref = geopipe.validate_grid_reference(tmp_path / 'report.json')
    assert grid_ref['grid_id'] == fake_grid.gid and grid_ref['tiles'] == 1

    monkeypatch.setattr(
        'landseg.geopipe.harmonize.validators.manifest_contract',
        lambda _fp: ({'name': 'img'}, {'name': 'lbl'}),
    )
    manifest_res = geopipe.validate_manifest_contract(
        tmp_path / 'manifest.json',
    )
    assert manifest_res['entry_count'] == 2

    monkeypatch.setattr(
        'landseg.geopipe.ingest.validators.pool_compatibility',
        lambda _s, _g: None,
    )
    pool_res = geopipe.validate_pool_compatibility(
        tmp_path / 'schema.json',
        tmp_path / 'report.json',
    )
    assert pool_res['grid_id'] == fake_grid.gid
    assert pool_res['schema_exists'] is False

    harm_paths = artifacts.HarmonizationPaths(tmp_path / 'harm')
    ing_paths = artifacts.IngestionPaths(tmp_path / 'ingest')
    monkeypatch.setattr(
        'landseg.geopipe.ingest.resolve_pending_ingestion_batches',
        lambda *_a, **_kw: [],
    )
    assert geopipe.validate_feature_specs(harm_paths, ing_paths)['status'] == 'skip'
    assert geopipe.validate_raster_alignment(harm_paths, ing_paths)['status'] == 'skip'

    monkeypatch.setattr(
        'landseg.geopipe.prepare.validators.dataset_semantics',
        lambda _s, _c=None: (
            types.SimpleNamespace(names=('red', 'nir')),
            types.SimpleNamespace(head_names=['lc']),
            'lc',
        ),
    )
    schema_fp = tmp_path / 'prep_schema.json'
    artifacts.Controller[dict](schema_fp).persist({
        'schema_id': 'data_schema/v0.1.0',
    })
    sem = geopipe.validate_prepare_semantics(schema_fp)
    assert sem['focal_head'] == 'lc' and sem['features'] == ['red', 'nir']


# ----- `build_dataspec` provenance & relocation tests
def test_build_dataspec_provenance_and_relocation(tmp_path):
    '''
    Given: Prepared schema with valid, stale, missing, or v0.1.1 provenance.
    When: Calling `geopipe.build_dataspec` before and after directory moves.
    Then: Resolve dataset lineage cleanly and reject broken/legacy schemas.
    '''
    ing_fp = _write_ingestion_schema(tmp_path / 'lakehouse', 'lakehouse')
    prep = tmp_path / 'run_42'
    _write_prepared_schema(prep, ing_fp)

    specs = geopipe.build_dataspec(artifacts.PreparationPaths(prep), mode='default')
    assert specs.name == 'lakehouse' and specs.splits.train

    bundle = tmp_path / 'bundle'
    moved = bundle / 'prepared_v1'
    shutil.copytree(prep, moved)
    shutil.copytree(ing_fp.parent.parent, bundle / 'lakehouse')
    shutil.rmtree(prep)
    shutil.rmtree(tmp_path / 'lakehouse')

    moved_specs = geopipe.build_dataspec(
        artifacts.PreparationPaths(moved),
        mode='default',
    )
    assert moved_specs.name == 'lakehouse'
    assert moved_specs.splits.train['row_000000_col_000000'].is_file()

    missing_prov = tmp_path / 'missing_prov'
    _write_prepared_schema(missing_prov, None, version='prepared_schema/v0.1.2')
    with pytest.raises(FileNotFoundError, match='no ingestion provenance'):
        geopipe.build_dataspec(artifacts.PreparationPaths(missing_prov), mode='default')

    legacy = tmp_path / 'legacy'
    _write_prepared_schema(legacy, None, version='prepared_schema/v0.1.1')
    with pytest.raises(artifacts.ArtifactError, match='Schema mismatch'):
        geopipe.build_dataspec(artifacts.PreparationPaths(legacy), mode='default')


# ----- domain pipeline logger tests
def test_domain_pipeline_loggers_persist_reports(tmp_path):
    '''
    Given: Grid, Harmonization, Ingestion, and Preparation loggers.
    When: Recording lifecycle stages, manifests, and closing each logger.
    Then: Persist structured report payloads conforming to `contracts`.
    '''
    spec = geo_core.GridSpec(
        crs='EPSG:32617',
        origin=(0.0, 1000.0),
        pixel_size=(10.0, 10.0),
        tile_size=(256, 256),
        tile_stride=(128, 128),
        grid_extent=(2560.0, 2560.0),
    )
    world_grid = geo_core.GridLayout(spec)
    grid_rep = tmp_path / 'grid_report.json'
    g_log = grid_pkg.GridLogger(
        name='g',
        log_file=grid_rep,
        enable_file_log=False,
    )
    g_log.init_summary(run_id='world-grid')
    g_log.set_grid_report(world_grid, tmp_path / 'grid.json')
    g_log.set_status('SUCCESS')
    g_log.close()
    grid_payload = artifacts.Controller[contracts.GridReportSchema](
        grid_rep,
    ).fetch()
    assert grid_payload['grid']['grid_id'] == world_grid.gid

    harm_rep = tmp_path / 'harm_report.json'
    h_log = harm_pkg.HarmonizationLogger(
        name='h',
        log_file=harm_rep,
        enable_file_log=False,
    )
    h_log.init_summary(run_id='run_0001')
    src = tmp_path / 'source.tif'
    src.write_bytes(b'x')
    h_log.add_source_provenance('s2', src)
    h_log.set_grid_reference('grid_utm17', tmp_path / 'grid.json')
    h_log.close()
    assert json.loads(harm_rep.read_text(encoding='utf-8'))['run_id'] == 'run_0001'

    ing_rep = tmp_path / 'ing_report.json'
    i_log = ingest_pkg.IngestionLogger(
        name='i',
        log_file=ing_rep,
        enable_file_log=False,
    )
    i_log.init_summary(run_id='run_0001')
    i_log.set_harmonization_reference(run_uid='harm_1', run_id='run_0001')
    i_log.close()
    ing_data = json.loads(ing_rep.read_text(encoding='utf-8'))
    assert ing_data['harmonization_run_uid'] == 'harm_1'

    prep_rep = tmp_path / 'prep_report.json'
    p_log = prep_pkg.PreparationLogger(
        name='p',
        log_file=prep_rep,
        enable_file_log=False,
    )
    p_log.init_summary(run_id='run_0001')
    p_log.set_data_partition({'status': 'created', 'duration_sec': 1.0})
    p_log.close()
    assert json.loads(prep_rep.read_text(encoding='utf-8'))['status'] == 'SUCCESS'


# ----- internal helpers
def _write_ingestion_schema(root: pathlib.Path, name: str) -> pathlib.Path:
    '''Write a minimal ingestion `DataSchema` and return its path.'''
    schema_fp = root / 'data_blocks' / 'schema.json'
    (root / 'data_blocks' / 'blocks').mkdir(parents=True, exist_ok=True)
    (root / 'domain_knowledge').mkdir(parents=True, exist_ok=True)
    artifacts.Controller[typing.Any](schema_fp).persist({
        'schema_id': 'data_schema/v0.1.0',
        'dataset': {
            'name': name,
            'last_updated': '',
            'dataprep_commit': '',
            'mapped_grids': [],
            'block_identity': 'grid|x',
            'data_source': {'image_paths': ['/v/img.tif'], 'label_paths': []},
            'image_schemes': {},
            'label_schemes': {},
        },
        'io_conventions': {
            'block_format': 'npz',
            'shapes': {'image_order': 'C,H,W', 'label_order': 'L,H,W'},
            'dtypes': {'image': 'float32', 'label': 'uint8'},
            'image_band_map': {'red': 0},
            'label_band_map': {'landcover': 0},
            'ignore_index': 255,
        },
        'tensor_shapes': {
            'image': {'order': 'C,H,W', 'shape': [1, 8, 8], 'C': 1, 'H': 8, 'W': 8},
            'label': {'order': 'L,H,W', 'shape': [1, 8, 8], 'L': 1, 'H': 8, 'W': 8},
        },
        'labels': {
            'label_num_cls': {'landcover': 2},
            'label_ignore_cls': {'landcover': [255]},
            'label_class_names': {'landcover': ['a', 'b']},
            'label_class_color_map': None,
            'label_taxonomy': {},
        },
    })
    return schema_fp


def _write_prepared_schema(
    prep_root: pathlib.Path,
    ingestion_schema: pathlib.Path | None,
    *,
    version: str = 'prepared_schema/v0.1.2',
) -> None:
    '''Write a minimal prepared `schema.json` with one dummy block file.'''
    block = prep_root / 'train_blocks' / 'row_000000_col_000000.npz'
    block.parent.mkdir(parents=True, exist_ok=True)
    block.write_bytes(b'block')
    artifacts_map: dict[str, str] = {}
    checksums: dict[str, str] = {}
    if ingestion_schema is not None:
        artifacts_map['ingestion_schema'] = str(ingestion_schema)
        checksums['ingestion_schema'] = hashlib.sha256(
            ingestion_schema.read_bytes()
        ).hexdigest()
    artifacts.Controller[typing.Any](prep_root / 'schema.json').persist({
        'schema_id': version,
        'creation_time': '',
        'artifacts': artifacts_map,
        'checksums': checksums,
        'train_blocks': {'row_000000_col_000000': str(block)},
        'val_blocks': {},
        'test_blocks': {},
        'label_stats': {'landcover': [1, 1]},
        'image_stats': {},
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0},
        'heads': {
            'head_names': ['landcover'],
            'head_parent': {'landcover': None},
            'head_parent_cls': {'landcover': None},
            'num_classes': {'landcover': 2},
            'class_names': {'landcover': ['a', 'b']},
            'ignore_classes': {'landcover': [255]},
        },
    })
