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


# ----- normalization, tiled window streaming & GeoTIFF writer tests
def test_normalize_image_window_contract():
    '''
    Given: A 3D image array, boolean validity mask, and band stats.
    When: Calling `normalize_image_window` across valid and invalid inputs.
    Then: Scale bands identically, fill invalid as 0.0, guard zero std.
    '''
    raw = numpy.array(
        [
            [[10.0, 20.0], [30.0, 999.0]],
            [[5.0, 5.0], [5.0, 999.0]],
        ],
        dtype=numpy.float32,
    )
    mask = numpy.array([[True, True], [True, False]], dtype=bool)
    stats = {
        'band_0': {'current_mean': 20.0, 'std': 10.0},
        'band_1': {'current_mean': 5.0, 'std': 0.0},
    }
    norm = rasters.normalize_image_window(raw, mask, stats)
    assert norm.dtype == numpy.float32
    numpy.testing.assert_allclose(norm[0], [[-1.0, 0.0], [1.0, 0.0]])
    numpy.testing.assert_allclose(norm[1], [[0.0, 0.0], [0.0, 0.0]])

    named = rasters.normalize_image_window(
        raw[:1],
        mask,
        {'nir': {'current_mean': 20.0, 'std': 5.0}},
        band_keys=['nir'],
    )
    numpy.testing.assert_allclose(named[0], [[-2.0, 0.0], [2.0, 0.0]])

    with pytest.raises(ValueError, match='3D image array'):
        rasters.normalize_image_window(raw[0], mask, stats)
    with pytest.raises(ValueError, match='valid_mask shape'):
        rasters.normalize_image_window(raw, mask[:1], stats)
    with pytest.raises(ValueError, match='band_keys'):
        rasters.normalize_image_window(raw, mask, stats, band_keys=['only_one'])
    with pytest.raises(KeyError, match='band_1'):
        rasters.normalize_image_window(raw, mask, {'band_0': stats['band_0']})


def test_resolve_band_indices_and_iter_tiled_windows(
    dummy_geotiff_factory,
):
    '''
    Given: Named and unlabeled rasters with nodata and an aligned mask.
    When: Resolving band indices and streaming `iter_tiled_windows`.
    Then: Reorder bands, cover edges cleanly, and mask invalid pixels.
    '''
    img_fp = dummy_geotiff_factory(
        filename='tile_src.tif',
        width=20,
        height=18,
        bands=2,
        crs='EPSG:32617',
        dtype=numpy.float32,
        nodata=-9999.0,
        descriptions=('red', 'nir'),
    )
    with rasterio.open(img_fp, 'r+') as dst:
        arr = numpy.full((2, 18, 20), 10.0, dtype=numpy.float32)
        arr[1] = 30.0
        arr[:, 0, 0] = -9999.0
        dst.write(arr)

    mask_fp = dummy_geotiff_factory(
        filename='tile_mask.tif',
        width=20,
        height=18,
        bands=1,
        crs='EPSG:32617',
        dtype=numpy.uint8,
    )
    with rasterio.open(mask_fp, 'r+') as dst:
        m = numpy.ones((1, 18, 20), dtype=numpy.uint8)
        m[0, 1, 1] = 0
        dst.write(m)

    info = rasters.get_info(img_fp)
    assert rasters.resolve_band_indices(info, band_map={'nir': 0, 'red': 1}) == [
        2,
        1,
    ]
    with pytest.raises(ValueError, match='missing required bands'):
        rasters.resolve_band_indices(info, band_map={'swir': 0})
    with pytest.raises(ValueError, match='does not match model band_map'):
        rasters.resolve_band_indices(
            info,
            band_map={'nir': 0, 'red': 1},
            band_order=['red'],
        )

    stats = {
        'band_0': {'current_mean': 20.0, 'std': 10.0},
        'band_1': {'current_mean': 10.0, 'std': 10.0},
    }
    windows = list(
        rasters.iter_tiled_windows(
            img_fp,
            patch_size=12,
            overlap=4,
            valid_mask_path=mask_fp,
            band_map={'nir': 0, 'red': 1},
            band_stats=stats,
        )
    )
    assert [(w.row_off, w.col_off) for w in windows] == [
        (0, 0),
        (0, 8),
        (6, 0),
        (6, 8),
    ]
    first = windows[0]
    assert first.patch.shape == (2, 12, 12)
    assert bool(first.valid_mask[0, 0]) is False
    assert bool(first.valid_mask[1, 1]) is False
    assert bool(first.valid_mask[2, 2]) is True
    numpy.testing.assert_allclose(first.patch[0, 2, 2], 1.0)
    numpy.testing.assert_allclose(first.patch[1, 2, 2], 0.0)
    numpy.testing.assert_allclose(first.patch[:, 0, 0], [0.0, 0.0])

    # small raster (< patch_size) edge-pads cleanly
    small_fp = dummy_geotiff_factory(
        filename='small_src.tif',
        width=10,
        height=8,
        bands=2,
        crs='EPSG:32617',
        dtype=numpy.float32,
    )
    small_wins = list(
        rasters.iter_tiled_windows(
            small_fp,
            patch_size=16,
            overlap=4,
            band_map={'a': 0, 'b': 1},
        )
    )
    assert len(small_wins) == 1
    assert small_wins[0].valid_h == 8 and small_wins[0].valid_w == 10
    assert small_wins[0].patch.shape == (2, 16, 16)

    with pytest.raises(ValueError, match='overlap must satisfy'):
        list(rasters.iter_tiled_windows(img_fp, patch_size=12, overlap=12))


def test_tiled_geotiff_writer_scratch_and_metadata(tmp_path, monkeypatch):
    '''
    Given: A scratch directory and two horizontal prediction strips.
    When: Writing strips through `TiledGeoTIFFWriter`.
    Then: Publish tiled GeoTIFF preserving CRS, transform, nodata, tags.
    '''
    out_fp = tmp_path / 'out' / 'species_class.tif'
    scratch_dpath = tmp_path / 'scratch'
    crs = rasters.CRS.from_string('EPSG:32617')
    tf = rasters.Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0)
    top = numpy.full((10, 20), 1, dtype=numpy.uint8)
    bot = numpy.full((8, 20), 2, dtype=numpy.uint8)
    bot[0, 0] = 255

    with rasters.TiledGeoTIFFWriter(
        out_fp,
        width=20,
        height=18,
        crs=crs,
        transform=tf,
        dtype='uint8',
        nodata=255,
        compress='deflate',
        block_size=256,
        scratch_dir=scratch_dpath,
        tags={'model': 'unet'},
        band_description='species',
    ) as writer:
        writer.write_strip(0, top)
        writer.write_strip(10, bot)

    assert out_fp.is_file()
    assert not list(scratch_dpath.iterdir())
    with rasterio.open(out_fp) as dst:
        assert dst.width == 20 and dst.height == 18
        assert dst.crs == crs and dst.transform == tf
        assert dst.nodata == 255
        assert dst.profile['tiled'] is True
        assert dst.profile['compress'] == 'deflate'
        assert dst.tags().get('model') == 'unet'
        assert dst.descriptions == ('species',)
        data = dst.read(1)
    numpy.testing.assert_array_equal(data[:10], top)
    numpy.testing.assert_array_equal(data[10:], bot)

    writer_closed = rasters.TiledGeoTIFFWriter(
        tmp_path / 'closed.tif',
        width=20,
        height=18,
        crs=crs,
        transform=tf,
    )
    with pytest.raises(RuntimeError, match='context manager'):
        writer_closed.write_strip(0, top)

    abort_fp = tmp_path / 'out' / 'aborted.tif'
    with pytest.raises(RuntimeError, match='mid-stream'):
        with rasters.TiledGeoTIFFWriter(
            abort_fp,
            width=20,
            height=18,
            crs=crs,
            transform=tf,
            scratch_dir=scratch_dpath,
        ) as writer:
            writer.write_strip(0, top)
            raise RuntimeError('mid-stream')
    assert not abort_fp.exists()
    assert not list(scratch_dpath.iterdir())

    def _boom_open(*_args, **_kwargs):
        raise OSError('boom')

    monkeypatch.setattr(rasterio, 'open', _boom_open)
    fail_enter_fp = tmp_path / 'out' / 'fail_enter.tif'
    with pytest.raises(OSError, match='boom'):
        with rasters.TiledGeoTIFFWriter(
            fail_enter_fp,
            width=20,
            height=18,
            crs=crs,
            transform=tf,
            scratch_dir=scratch_dpath,
        ):
            pass
    assert not fail_enter_fp.exists()
    assert not list(scratch_dpath.iterdir())


def test_alignment_mixed_dtype_tiling_and_overview(
    dummy_geotiff_factory,
    tmp_path,
):
    '''
    Given: A mixed-dtype VRT with distinct per-band nodata sentinels.
    When: Checking alignment, streaming windows, and reading an overview.
    Then: Mask per-band nodata, handle mixed dtypes, and downsample cleanly.
    '''
    u16_fp = dummy_geotiff_factory(
        filename='mix_u16.tif',
        width=20,
        height=16,
        bands=1,
        crs='EPSG:32617',
        dtype=numpy.uint16,
        nodata=0,
        descriptions=('red',),
        data_gen_func=lambda shape, _: numpy.full(shape, 10, numpy.uint16),
    )
    with rasterio.open(u16_fp, 'r+') as dst:
        arr = dst.read(1)
        arr[0, 0] = 0
        dst.write(arr, 1)

    f32_fp = dummy_geotiff_factory(
        filename='mix_f32.tif',
        width=20,
        height=16,
        bands=1,
        crs='EPSG:32617',
        dtype=numpy.float32,
        nodata=-9999.0,
        descriptions=('dem',),
        data_gen_func=lambda shape, _: numpy.full(shape, 5.0, numpy.float32),
    )
    with rasterio.open(f32_fp, 'r+') as dst:
        arr = dst.read(1)
        arr[1, 1] = -9999.0
        dst.write(arr, 1)

    vrt_fp = tmp_path / 'mixed_predict.vrt'
    rasters.stack_rasters([u16_fp, f32_fp], vrt_fp)
    info = rasters.get_info(vrt_fp)
    rasters.check_raster_alignment(info, rasters.get_info(u16_fp))

    shifted = rasters.get_info(
        dummy_geotiff_factory(
            filename='shifted.tif',
            width=20,
            height=16,
            bands=1,
            crs='EPSG:32617',
            transform=rasters.Affine(20.0, 0.0, 500010.0, 0.0, -20.0, 6000000.0),
        )
    )
    with pytest.raises(ValueError, match='transform differs'):
        rasters.check_raster_alignment(info, shifted, label='shifted')

    wins = list(
        rasters.iter_tiled_windows(
            vrt_fp,
            patch_size=16,
            overlap=0,
            band_map={'red': 0, 'dem': 1},
        )
    )
    assert wins[0].patch.shape == (2, 16, 16)
    assert bool(wins[0].valid_mask[0, 0]) is False
    assert bool(wins[0].valid_mask[1, 1]) is False
    assert bool(wins[0].valid_mask[2, 2]) is True

    overview = rasters.read_overview(f32_fp, band=1, max_side=8)
    assert overview.shape == (6, 8)
    with pytest.raises(ValueError, match='max_side'):
        rasters.read_overview(f32_fp, max_side=0)
