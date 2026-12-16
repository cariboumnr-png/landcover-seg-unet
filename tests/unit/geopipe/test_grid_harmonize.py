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

'''Boundary unit tests for `landseg.geopipe.grid` and `harmonize`.'''

# standard imports
import dataclasses
import json
import pathlib
# third-party imports
import pytest
# local imports
import landseg.configs as configs
import landseg.geopipe.core as geo_core
import landseg.geopipe.grid as grid_pkg
import landseg.geopipe.harmonize.manifest as manifest_pkg
import landseg.runtime as runtime


# ----- world grid lifecycle & preflight validation tests
def test_prepare_world_grid_lifecycle_and_validation(
    dummy_geotiff_factory,
    tmp_path,
):
    '''
    Given: World grid configs in `ref`, `manual`, and invalid modes.
    When: Calling `grid.validators.grid_specs` and `grid.prepare_world_grid`.
    Then: Build and cache `GridLayout` artifacts, then reload from disk.
    '''
    ref_fp = dummy_geotiff_factory(
        filename='ref_raster.tif',
        width=16,
        height=16,
        bands=1,
        crs='EPSG:32617',
    )
    root_cfg = configs.RootConfig()
    ref_cfg = dataclasses.replace(
        root_cfg.data.world_grid,
        tile_size=(8, 8),
        tile_stride=(4, 4),
        mode='ref',
        ref_fpath=str(ref_fp),
        output_dpath=str(tmp_path / 'grids'),
    )
    assert grid_pkg.validators.grid_specs(ref_cfg).crs == 'EPSG:32617'

    manual_specs = dataclasses.replace(
        root_cfg.data.world_grid.manual_specs,
        crs_string='EPSG:32617',
        origin=(500000.0, 5000000.0),
        pixel_size=(10.0, 10.0),
        extent_in_crs_units=(160.0, 160.0),
    )
    man_cfg = dataclasses.replace(
        root_cfg.data.world_grid,
        tile_size=(8, 8),
        tile_stride=(4, 4),
        mode='manual',
        manual_specs=manual_specs,
        output_dpath=str(tmp_path / 'grids_manual'),
    )
    is_loaded, grid_fp, layout = grid_pkg.prepare_world_grid(man_cfg)
    assert is_loaded is False and len(layout) == 16 and grid_fp.is_file()

    is_loaded_2, grid_fp_2, layout_2 = grid_pkg.prepare_world_grid(man_cfg)
    assert is_loaded_2 is True and grid_fp_2 == grid_fp
    assert layout_2.gid == layout.gid

    bad_cfg = dataclasses.replace(ref_cfg, mode='invalid')
    with pytest.raises(configs.ConfigValidationError, match='Grid mode'):
        bad_cfg.validate()


def test_prepare_world_grid_geojson_export_and_noop(tmp_path):
    '''
    Given: World grid configs with `export_geojson` True and False.
    When: Calling `prepare_world_grid` across build, reload, and load_only.
    Then: Emit/backfill GeoJSON by default and skip when disabled.
    '''
    root_cfg = configs.RootConfig()
    manual_specs = dataclasses.replace(
        root_cfg.data.world_grid.manual_specs,
        crs_string='EPSG:32617',
        origin=(500000.0, 5000000.0),
        pixel_size=(10.0, 10.0),
        extent_in_crs_units=(160.0, 160.0),
    )

    on_cfg = dataclasses.replace(
        root_cfg.data.world_grid,
        tile_size=(8, 8),
        tile_stride=(8, 8),
        mode='manual',
        manual_specs=manual_specs,
        output_dpath=str(tmp_path / 'grids_on'),
    )
    assert on_cfg.export_geojson is True
    _, grid_fp, layout = grid_pkg.prepare_world_grid(on_cfg)
    geojson_fp = grid_fp.with_suffix('.geojson')
    assert geojson_fp.is_file()
    geojson_data = json.loads(geojson_fp.read_text(encoding='utf-8'))
    assert geojson_data['type'] == 'FeatureCollection'
    assert len(geojson_data['features']) == len(layout)

    geojson_fp.unlink()
    _, _, _ = grid_pkg.prepare_world_grid(
        on_cfg,
        load_only=True,
        override_grid_fpath=grid_fp,
    )
    assert not geojson_fp.exists()

    _, _, _ = grid_pkg.prepare_world_grid(on_cfg)
    assert geojson_fp.is_file()

    off_cfg = dataclasses.replace(
        on_cfg,
        output_dpath=str(tmp_path / 'grids_off'),
        export_geojson=False,
    )
    _, off_grid_fp, _ = grid_pkg.prepare_world_grid(off_cfg)
    assert off_grid_fp.is_file()
    assert not off_grid_fp.with_suffix('.geojson').exists()


def test_grid_to_geojson_feature_collection_properties():
    '''
    Given: A `GridLayout` with overlapping stride in `EPSG:32617`.
    When: Serializing via `grid.grid_to_geojson`.
    Then: Emit closed WGS84 polygon rings, metadata, and base-tile flags.
    '''
    spec = geo_core.GridSpec(
        crs='EPSG:32617',
        origin=(500000.0, 5000000.0),
        pixel_size=(10.0, 10.0),
        tile_size=(128, 128),
        tile_stride=(64, 64),
        grid_extent=(2560.0, 2560.0),
    )
    layout = geo_core.GridLayout(spec)
    geojson = grid_pkg.grid_to_geojson(layout)

    assert geojson['type'] == 'FeatureCollection'
    assert geojson['properties']['gid'] == layout.gid
    assert geojson['properties']['total_tiles'] == len(layout)
    assert len(geojson['features']) == len(layout)

    feat0 = geojson['features'][0]
    ring0 = feat0['geometry']['coordinates'][0]
    assert feat0['id'] == geo_core.xy_name((0, 0))
    assert feat0['properties']['is_base_tile'] is True
    assert len(ring0) == 5 and ring0[0] == ring0[-1]
    assert all(
        -180.0 <= pt[0] <= 180.0 and -90.0 <= pt[1] <= 90.0
        for pt in ring0
    )
    assert feat0['properties']['native_bounds'] == [
        500000.0,
        4998720.0,
        501280.0,
        5000000.0,
    ]
    stride_feat = next(
        f for f in geojson['features']
        if f['properties']['x_px'] == 64 and f['properties']['y_px'] == 0
    )
    assert stride_feat['properties']['is_base_tile'] is False


# ----- dataset manifest builder & normalizer tests
def test_dataset_manifest_builder_compile_and_materialize(
    tmp_path: pathlib.Path
):
    '''
    Given: Feature, domain, and label layers configured via builder.
    When: Compiling, serializing to JSON/YAML, and reloading.
    Then: Produce normalized manifest entries and reject duplicate names.
    '''
    with pytest.raises(
        manifest_pkg.DatasetManifestError,
        match='Manifest has no raster entries',
    ):
        manifest_pkg.DatasetManifestBuilder().compile()

    s2_fp = tmp_path / 's2.tif'
    geo_fp = tmp_path / 'geology.tif'
    lc_fp = tmp_path / 'landcover.tif'
    for fp in (s2_fp, geo_fp, lc_fp):
        fp.write_bytes(b'dummy')

    builder = manifest_pkg.DatasetManifestBuilder()
    builder.add_feature(
        name='sentinel2',
        path=s2_fp,
        bands=['blue', 'green', 'red', 'nir'],
        schemes={'rgb': ['blue', 'green', 'red']},
    )
    builder.add_domain(
        name='geology',
        path=geo_fp,
        num_cls=4,
        index_base=1,
        ignore_cls=[255],
    )
    builder.add_label(
        name='landcover',
        path=lc_fp,
        num_cls=2,
        index_base=1,
        ignore_cls=[255],
        classes={1: 'coniferous', 2: 'deciduous'},
        color_map={1: (34, 139, 34), 2: (218, 165, 32)},
        schemes={
            'binary': {
                'reclass': {'1': [1, 2]},
                'reclass_name': {'1': 'forest'},
            },
        },
    )
    compiled = builder.compile()
    assert [e['category'] for e in compiled] == ['features', 'domains', 'labels']
    assert compiled[0]['schemes'] == {'rgb': ('blue', 'green', 'red')}
    cat_specs = compiled[1]['categorical_specs']
    assert cat_specs is not None
    assert cat_specs['num_cls'] == 4

    builder.materialize(tmp_path, name='manifest')
    reloaded = manifest_pkg.DatasetManifestBuilder.from_file(
        tmp_path / 'manifest.json'
    )
    assert len(reloaded.compile()) == 3

    dup = manifest_pkg.DatasetManifestBuilder()
    dup.add_feature(name='img', path=s2_fp, bands=['b1'])
    dup.add_feature(name='img', path=s2_fp, bands=['b1'])
    with pytest.raises(
        manifest_pkg.DatasetManifestError,
        match='Duplicated raster name: img',
    ):
        dup.compile()


def test_normalize_manifest_entry_features_and_labels(tmp_path: pathlib.Path):
    '''
    Given: Raw feature and label manifest dicts with valid/invalid specs.
    When: Normalizing entries with `normalize_manifest_entry`.
    Then: Normalize tuples/mappings cleanly and reject out-of-range specs.
    '''
    sample_fp = tmp_path / 'sample.tif'
    sample_fp.write_bytes(b'tiff')

    feat = manifest_pkg.normalize_manifest_entry({
        'name': 's2',
        'path': sample_fp,
        'band_mapping': {1: 'blue', 2: 'green', 3: 'red'},
        'category': 'features',
        'schemes': {'rgb': ['blue', 'green', 'red']},
    })
    assert feat['schemes'] == {'rgb': ('blue', 'green', 'red')}

    with pytest.raises(
        runtime.validator.ValidationError,
        match='not in allowed range',
    ):
        manifest_pkg.normalize_manifest_entry({
            'name': 'bad_s2',
            'path': sample_fp,
            'band_mapping': {1: 'blue', 2: 'green'},
            'category': 'features',
            'schemes': {'bad': ['blue', 'swir1']},
        })

    with pytest.raises(ValueError, match='non-empty list'):
        manifest_pkg.normalize_manifest_entry({
            'name': 'empty_scheme',
            'path': sample_fp,
            'band_mapping': {1: 'blue'},
            'category': 'features',
            'schemes': {'empty': []},
        })

    lbl = manifest_pkg.normalize_manifest_entry({
        'name': 'lc',
        'path': sample_fp,
        'band_mapping': {1: 'landcover'},
        'category': 'labels',
        'categorical_specs': {
            'index_base': 1,
            'num_cls': 3,
            'ignore_cls': [255],
            'class_name': {'1': 'conifer', '2': 'decid', '3': 'water'},
            'color_map': {'1': [0, 100, 0], '2': [34, 139, 34], '3': [0, 0, 255]},
        },
        'schemes': {
            'binary': {
                'reclass': {'1': [1, 2], '2': [3]},
                'reclass_name': {'1': 'forest', '2': 'water'},
            },
        },
    })
    lbl_specs = lbl['categorical_specs']
    assert lbl_specs is not None
    assert lbl_specs['ignore_cls'] == (255,)
    schemes = lbl['schemes']
    assert isinstance(schemes, dict)
    binary_scheme = schemes['binary']
    assert isinstance(binary_scheme, dict)
    assert binary_scheme['reclass'] == {'1': (1, 2), '2': (3,)}

    with pytest.raises(runtime.validator.ValidationError, match='maximum 2'):
        manifest_pkg.normalize_manifest_entry({
            'name': 'bad_lc',
            'path': sample_fp,
            'band_mapping': {1: 'landcover'},
            'category': 'labels',
            'categorical_specs': {
                'index_base': 1,
                'num_cls': 2,
                'ignore_cls': [255],
            },
            'schemes': {
                'bad': {'reclass': {'1': [1, 5]}, 'reclass_name': {'1': 'x'}},
            },
        })
