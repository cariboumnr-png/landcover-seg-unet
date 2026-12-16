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

'''Boundary unit tests for `landseg.geopipe.rasters`.'''

# standard imports
import pathlib
import xml.etree.ElementTree
# third-party imports
import numpy
import pytest
import rasterio
# local imports
import landseg.geopipe.rasters as rasters


# ----- spatial geometry helper tests
def test_check_raster_crs_and_resolution():
    '''
    Given: Matching and mismatched CRS definitions and affine transforms.
    When: Calling `check_raster_crs` and `check_raster_resolution`.
    Then: Return canonical CRS / pixel sizes and reject mismatches.
    '''
    assert rasters.check_raster_crs('EPSG:3161', 'EPSG:3161') == 'EPSG:3161'
    assert rasters.check_raster_crs('EPSG:4326') == 'EPSG:4326'
    with pytest.raises(ValueError, match='CRS does not match'):
        rasters.check_raster_crs('EPSG:3161', 'EPSG:4326')
    with pytest.raises(ValueError, match='valid primary CRS'):
        rasters.check_raster_crs(None)

    t1 = rasters.Affine(10.0, 0.0, 100.0, 0.0, -10.0, 500.0)
    t2 = rasters.Affine(10.0, 0.0, 200.0, 0.0, -10.0, 600.0)
    assert rasters.check_raster_resolution(t1, t2) == (10.0, 10.0)
    assert rasters.check_raster_resolution(t1) == (10.0, 10.0)

    bad_t = rasters.Affine(20.0, 0.0, 0.0, 0.0, -20.0, 0.0)
    with pytest.raises(ValueError, match='different pixel sizes'):
        rasters.check_raster_resolution(t1, bad_t)


def test_overlap_and_reproject_bounds():
    '''
    Given: Overlapping, disjoint, and geographic bounding boxes.
    When: Computing overlap bounds and reprojecting CRS extents.
    Then: Intersect overlaps, reproject coordinates, reject disjoint boxes.
    '''
    inter = rasters.compute_overlap_bounds(
        (0.0, 0.0, 100.0, 100.0),
        (50.0, 50.0, 150.0, 150.0),
    )
    assert inter == rasters.BoundingBox(50.0, 50.0, 100.0, 100.0)

    single = rasters.compute_overlap_bounds((10.0, 20.0, 30.0, 40.0))
    assert single == rasters.BoundingBox(10.0, 20.0, 30.0, 40.0)

    with pytest.raises(ValueError, match='overlapping spatial bounds'):
        rasters.compute_overlap_bounds(
            (0.0, 0.0, 10.0, 10.0),
            (20.0, 20.0, 30.0, 30.0),
        )

    proj = rasters.reproject_bounds(
        (-80.0, 40.0, -79.0, 41.0),
        'EPSG:4326',
        'EPSG:3857',
    )
    assert isinstance(proj, rasters.BoundingBox)
    assert proj.left < proj.right and proj.bottom < proj.top
    assert round(proj.left) == -8905559

    lon_xs, lat_ys = rasters.reproject_coords(
        [500000.0, 501000.0],
        [5000000.0, 5001000.0],
        'EPSG:32617',
        'EPSG:4326',
    )
    assert len(lon_xs) == 2 and len(lat_ys) == 2
    assert -82.0 < lon_xs[0] < -80.0 and 44.0 < lat_ys[0] < 46.0
    assert rasters.reproject_coords(
        [10.0],
        [20.0],
        'EPSG:4326',
        'EPSG:4326',
    ) == ([10.0], [20.0])
    assert rasters.reproject_coords([], [], 'EPSG:32617', 'EPSG:4326') == ([], [])
    with pytest.raises(ValueError, match='equal length'):
        rasters.reproject_coords([1.0], [1.0, 2.0], 'EPSG:32617', 'EPSG:4326')


# ----- raster I/O & window reading tests
def test_read_rasters_and_dataset_info(dummy_geotiff_factory):
    '''
    Given: Valid and missing GeoTIFF files with band descriptions.
    When: Opening rasters and inspecting `DatasetInfo.band_map`.
    Then: Yield open/closed readers cleanly and map normalized band names.
    '''
    r1 = dummy_geotiff_factory(
        filename='r1.tif',
        width=10,
        height=10,
        bands=2,
        dtype=numpy.uint8,
    )
    with rasterio.open(r1, 'r+') as src:
        src.set_band_description(1, 'RED')
        src.set_band_description(2, 'Green')

    with rasters.read_raster(r1) as reader:
        assert reader.width == 10 and not reader.closed
        info_from_reader = rasters.get_info(reader)
        assert info_from_reader.count == 2
    assert reader.closed

    with rasters.read_rasters(r1, None) as (rd1, none_rd):
        assert rd1 is not None and none_rd is None
    assert rd1.closed

    info = rasters.get_info(r1)
    assert info.band_map == {'red': 0, 'green': 1}

    with pytest.raises(FileNotFoundError, match='Raster not found'):
        with rasters.read_raster(pathlib.Path('/nonexistent/missing.tif')):
            pass

    no_desc = dummy_geotiff_factory(
        filename='no_desc.tif',
        width=5,
        height=5,
        bands=2,
    )
    assert rasters.get_info(no_desc).band_map == {'band_1': 0, 'band_2': 1}

    dup_desc = dummy_geotiff_factory(
        filename='dup_desc.tif',
        width=5,
        height=5,
        bands=2,
    )
    with rasterio.open(dup_desc, 'r+') as src:
        src.set_band_description(1, 'BLUE')
        src.set_band_description(2, 'BLUE')
    with pytest.raises(ValueError, match='Duplicated band names detected'):
        _ = rasters.get_info(dup_desc).band_map


def test_read_window_modes_and_mixed_dtypes(dummy_geotiff_factory, tmp_path):
    '''
    Given: Multi-band and mixed-dtype rasters across edge modes.
    When: Reading windows with reflect padding, index selection, or mixed types.
    Then: Return expected shapes/dtypes and reject invalid edge modes.
    '''
    r = dummy_geotiff_factory(
        filename='win.tif',
        width=20,
        height=20,
        bands=3,
        dtype=numpy.uint8,
    )
    win = rasters.Window(2, 2, 8, 8)  # type: ignore
    with rasters.read_raster(r) as src:
        assert rasters.read_window(src, win).shape == (3, 8, 8)
        assert rasters.read_window(src, win, indexes=1).shape == (8, 8)

        pad_win = rasters.Window(0, 0, 5, 5)  # type: ignore
        reflected_all = rasters.read_window(
            src,
            pad_win,
            padding=2,
            edge_mode='reflect',
        )
        assert reflected_all.shape == (3, 9, 9)

        reflected_b1 = rasters.read_window(
            src,
            pad_win,
            indexes=1,
            padding=2,
            edge_mode='reflect',
        )
        assert reflected_b1.shape == (9, 9)

        with pytest.raises(ValueError, match='Invalid edge mode'):
            rasters.read_window(src, pad_win, edge_mode='unsupported')  # type: ignore

    u8 = dummy_geotiff_factory(
        filename='b_u8.tif',
        width=10,
        height=10,
        bands=1,
        dtype=numpy.uint8,
    )
    f32 = dummy_geotiff_factory(
        filename='b_f32.tif',
        width=10,
        height=10,
        bands=1,
        dtype=numpy.float32,
    )
    mixed_vrt = tmp_path / 'mixed.vrt'
    rasters.stack_rasters([u8, f32], mixed_vrt)
    with rasters.read_raster(mixed_vrt) as src:
        arr = rasters.read_window(
            src,
            rasters.Window(2, 2, 4, 4),  # type: ignore
            edge_mode='boundless',
        )
        assert arr.shape == (2, 4, 4) and arr.dtype == numpy.float32


# ----- mosaic, stacking, masking, and VRT metadata tests
def test_build_vrt_mosaic_validation_reprojection_and_aligned(
    dummy_geotiff_factory,
    tmp_path,
):
    '''
    Given: Multi-UTM tiles, adjacent aligned tiles, categorical tiles,
        and mismatched tile pairs.
    When: Invoking `build_vrt_mosaic`.
    Then: Reject mismatched inputs, reproject multi-zone inputs, and write
        relative categorical paths.
    '''
    with pytest.raises(ValueError, match='cannot be empty'):
        rasters.build_vrt_mosaic(
            input_paths=[],
            output_path=tmp_path / 'empty.vrt',
        )
    with pytest.raises(FileNotFoundError, match='Source raster not found'):
        rasters.build_vrt_mosaic(
            input_paths=[tmp_path / 'missing.tif'],
            output_path=tmp_path / 'm.vrt',
        )

    b10 = dummy_geotiff_factory(
        filename='b10.tif',
        bands=10,
        crs='EPSG:3161',
        dtype=numpy.uint16,
    )
    b1_u8 = dummy_geotiff_factory(
        filename='b1.tif',
        bands=1,
        crs='EPSG:3161',
        dtype=numpy.uint8,
    )
    b1_f32 = dummy_geotiff_factory(
        filename='f1.tif',
        bands=1,
        crs='EPSG:3161',
        dtype=numpy.float32,
    )
    with pytest.raises(ValueError, match='Band count mismatch'):
        rasters.build_vrt_mosaic(
            input_paths=[b10, b1_u8],
            output_path=tmp_path / 'err_b.vrt',
        )
    with pytest.raises(ValueError, match='Data types mismatch'):
        rasters.build_vrt_mosaic(
            input_paths=[b1_u8, b1_f32],
            output_path=tmp_path / 'err_dt.vrt',
        )

    t_u16 = dummy_geotiff_factory(
        filename='u16.tif',
        width=16,
        height=16,
        bands=3,
        crs='EPSG:32616',
        transform=rasters.Affine(20.0, 0.0, 300000.0, 0.0, -20.0, 5000000.0),
        dtype=numpy.uint16,
        nodata=0,
    )
    t_u17 = dummy_geotiff_factory(
        filename='u17.tif',
        width=16,
        height=16,
        bands=3,
        crs='EPSG:32617',
        transform=rasters.Affine(20.0, 0.0, 500000.0, 0.0, -20.0, 5000000.0),
        dtype=numpy.uint16,
        nodata=0,
    )
    mosaic_vrt = rasters.build_vrt_mosaic(
        input_paths=[t_u16, t_u17],
        output_path=tmp_path / 'multi_utm.vrt',
        target_crs='EPSG:3161',
        target_resolution=20.0,
    )
    with rasterio.open(mosaic_vrt) as ds:
        assert ds.crs.to_string() == 'EPSG:3161' and ds.count == 3

    cat1 = dummy_geotiff_factory(
        filename='cat1.tif',
        width=10,
        height=10,
        bands=1,
        crs='EPSG:3161',
        dtype=numpy.uint8,
        nodata=255,
    )
    cat2 = dummy_geotiff_factory(
        filename='cat2.tif',
        width=10,
        height=10,
        bands=1,
        crs='EPSG:3161',
        dtype=numpy.uint8,
        nodata=255,
    )
    cat_vrt = rasters.build_vrt_mosaic(
        input_paths=[cat1, cat2],
        output_path=tmp_path / 'cat.vrt',
        is_categorical=True,
        relative_paths=True,
    )
    tree = xml.etree.ElementTree.parse(cat_vrt)
    sources = tree.findall('.//SourceFilename')
    assert len(sources) == 2
    assert all(s.attrib.get('relativeToVRT') == '1' for s in sources)


def test_stack_rasters_unify_mask_and_vrt_tags(
    dummy_geotiff_factory,
    tmp_path,
):
    '''
    Given: Multi-sensor aligned TIFFs and metadata tags.
    When: Calling `stack_rasters`, `unify_nodata_mask`, and VRT tag helpers.
    Then: Compose stacked VRT, generate binary valid masks, and parse tags.
    '''
    opt = dummy_geotiff_factory(
        filename='opt.tif',
        width=20,
        height=20,
        bands=10,
        dtype=numpy.uint16,
    )
    dem = dummy_geotiff_factory(
        filename='dem.tif',
        width=20,
        height=20,
        bands=1,
        dtype=numpy.float32,
    )
    comp = rasters.stack_rasters(
        [opt, dem],
        tmp_path / 'composite.vrt',
        dataset_tags={'sensor': 'sentinel2'},
    )
    with rasterio.open(comp) as dst:
        assert dst.count == 11 and dst.tags().get('sensor') == 'sentinel2'

    with pytest.raises(ValueError, match='source_paths list cannot be empty'):
        rasters.stack_rasters([], tmp_path / 'empty.vrt')
    with pytest.raises(ValueError, match='different dimensions'):
        big = dummy_geotiff_factory(filename='big.tif', width=30, height=30)
        rasters.stack_rasters([opt, big], tmp_path / 'bad_dim.vrt')
    with pytest.raises(ValueError, match='band_tags length must equal'):
        rasters.stack_rasters(
            [dem],
            tmp_path / 'bad_tags.vrt',
            band_tags=[{'k': '1'}, {'k': '2'}],
        )

    mask_vrt = tmp_path / 'valid_mask.vrt'
    mask_tif = tmp_path / 'valid_mask.tif'
    rasters.unify_nodata_mask(opt, mask_vrt)
    rasters.unify_nodata_mask(opt, mask_tif)
    rasters.add_band_description_to_vrt(mask_vrt, {1: 'mask_channel'})
    rasters.add_tag_to_vrt(mask_vrt, processed='true', empty_val=None)
    with rasterio.open(mask_vrt) as dst:
        assert dst.descriptions[0] == 'mask_channel'
        assert dst.tags()['processed'] == 'true'
    with rasterio.open(mask_tif) as dst:
        assert dst.driver == 'GTiff' and dst.count == 1
    with pytest.raises(ValueError, match='Expected 1 band descriptions'):
        rasters.add_band_description_to_vrt(mask_vrt, {1: 'a', 2: 'b'})

    assert rasters.parse_vrt_tag('{"a": 1, "b": [2, 3]}') == {'a': 1, 'b': [2, 3]}
    assert rasters.parse_vrt_tag("{'key': 'value'}") == {'key': 'value'}
    assert rasters.parse_vrt_tag('plain_string') == 'plain_string'


# ----- warp & resampling tests
def test_warp_vrt_gtiff_and_resampling(dummy_geotiff_factory, tmp_path):
    '''
    Given: Multi-band and integer categorical rasters in UTM 17N.
    When: Resolving resampling modes, writing warped VRTs and GeoTIFFs.
    Then: Reproject cleanly to EPSG:3161 with expected tags and dtypes.
    '''
    alg_cat = rasters.resolve_resampling_algorithm(
        'bilinear',
        is_categorical=True,
    )
    assert alg_cat == rasters.Resampling.nearest
    alg_num = rasters.resolve_resampling_algorithm(
        'cubic',
        is_categorical=False,
    )
    assert alg_num == rasters.Resampling.cubic
    alg_unk = rasters.resolve_resampling_algorithm(
        'unknown',
        is_categorical=False,
    )
    assert alg_unk == rasters.Resampling.bilinear

    assert rasters.is_same_crs('EPSG:3161', 'EPSG:3161')
    assert not rasters.is_same_crs('EPSG:3161', 'EPSG:4326')
    assert rasters.is_same_crs(None, None)
    assert not rasters.is_same_crs('EPSG:3161', None)

    dst_crs = rasters.CRS.from_string('EPSG:3161')
    dst_tf = rasters.Affine(20.0, 0.0, 500000.0, 0.0, -20.0, 6000000.0)

    s2 = dummy_geotiff_factory(
        filename='s2.tif',
        width=40,
        height=40,
        bands=4,
        crs='EPSG:32617',
        dtype=numpy.uint16,
    )
    warped_vrt = rasters.write_warped_vrt(
        src=s2,
        output_path=tmp_path / 'warped.vrt',
        crs=dst_crs,
        transform=dst_tf,
        width=30,
        height=30,
        resampling=rasters.Resampling.bilinear,
        nodata=0.0,
        dtype='float32',
    )
    with rasterio.open(warped_vrt) as dst:
        assert dst.crs.to_string() == 'EPSG:3161' and dst.count == 4
        assert dst.dtypes[0] == 'float32' and dst.nodata == 0.0

    warped_tif = rasters.write_warped_gtiff(
        src=s2,
        output_path=tmp_path / 'warped.tif',
        crs=dst_crs,
        transform=dst_tf,
        width=30,
        height=30,
        resampling=rasters.Resampling.nearest,
        tags={'source': 'sentinel2'},
        band_descriptions={1: 'blue', 2: 'green'},
    )
    with rasterio.open(warped_tif) as dst:
        assert dst.crs == dst_crs and dst.profile.get('compress') == 'deflate'
        assert dst.tags().get('source') == 'sentinel2'
        assert dst.descriptions[:2] == ('blue', 'green')
