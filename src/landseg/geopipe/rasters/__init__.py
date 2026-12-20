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
Top-level namespace for `landseg.geopipe.rasters`.

Exposes raster warping, stacking, masking, geometry, and I/O APIs.

Public APIs:
    - `Affine`: Type alias for raster Affine transform.
    - `BoundingBox`: Type alias for raster bounding box.
    - `CRS`: Type alias for raster coordinate reference system.
    - `DatasetInfo`: Container for structural raster dataset info.
    - `DatasetReader`: Type alias for opened raster reader.
    - `Resampling`: Type alias for raster resampling algorithms.
    - `TileWindow`: Normalized raster tile window and validity mask.
    - `TiledGeoTIFFWriter`: Context-managed tiled BigTIFF strip writer.
    - `Window`: Type alias for pixel window offset and dimensions.
    - `add_band_description_to_vrt`: Add band description labels to VRT.
    - `add_tag_to_vrt`: Add metadata tags to a VRT raster file.
    - `build_vrt_mosaic`: Merge multiple raster tiles into a mosaic VRT.
    - `check_raster_alignment`: Verify dimensions, CRS, res, and transform.
    - `check_raster_crs`: Verify coordinate reference system alignment.
    - `check_raster_resolution`: Verify pixel size consistency.
    - `compute_overlap_bounds`: Calculate intersected bounding box.
    - `compute_valid_mask`: Build 2D boolean valid mask from 3D array.
    - `get_info`: Retrieve structured dataset info from a raster.
    - `is_same_crs`: Compare two CRS definitions for equality.
    - `iter_tiled_windows`: Stream row-ordered overlapping tile windows.
    - `normalize_image_window`: Normalize 3D `(C, H, W)` image array.
    - `parse_vrt_tag`: Decode serialized JSON or literal VRT tag value.
    - `read_overview`: Read downsampled single-band overview array.
    - `read_raster`: Context manager yielding an open dataset reader.
    - `read_rasters`: Context manager yielding multiple dataset readers.
    - `read_window`: Read array window with optional edge padding.
    - `reproject_bounds`: Reproject bounding box to destination CRS.
    - `reproject_coords`: Reproject coordinate sequences to target CRS.
    - `resolve_band_indices`: Resolve 1-based band indices for reading.
    - `resolve_resampling_algorithm`: Resolve rasterio resampling enum.
    - `stack_rasters`: Stack spatially aligned rasters into a VRT.
    - `unify_nodata_mask`: Create 1-band valid pixel mask across bands.
    - `write_warped_gtiff`: Write a materialized tiled GeoTIFF to disk.
    - `write_warped_vrt`: Write a virtual warped raster (VRT) to disk.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'Affine',
    'BoundingBox',
    'CRS',
    'DatasetInfo',
    'DatasetReader',
    'Resampling',
    'TileWindow',
    'TiledGeoTIFFWriter',
    'Window',
    'add_band_description_to_vrt',
    'add_tag_to_vrt',
    'build_vrt_mosaic',
    'check_raster_alignment',
    'check_raster_crs',
    'check_raster_resolution',
    'compute_overlap_bounds',
    'compute_valid_mask',
    'get_info',
    'is_same_crs',
    'iter_tiled_windows',
    'normalize_image_window',
    'parse_vrt_tag',
    'read_overview',
    'read_raster',
    'read_rasters',
    'read_window',
    'reproject_bounds',
    'reproject_coords',
    'resolve_band_indices',
    'resolve_resampling_algorithm',
    'stack_rasters',
    'unify_nodata_mask',
    'write_warped_gtiff',
    'write_warped_vrt',
]


# for static check
if typing.TYPE_CHECKING:
    from ._types import (
        Affine,
        BoundingBox,
        CRS,
        DatasetReader,
        Resampling,
        Window,
    )
    from .geometry import (
        check_raster_alignment,
        check_raster_crs,
        check_raster_resolution,
        compute_overlap_bounds,
        reproject_bounds,
        reproject_coords,
    )
    from .io import (
        DatasetInfo,
        get_info,
        read_overview,
        read_raster,
        read_rasters,
        read_window,
    )
    from .mask import (
        compute_valid_mask,
        unify_nodata_mask,
    )
    from .mosaic import build_vrt_mosaic
    from .normalize import normalize_image_window
    from .stack import stack_rasters
    from .tiling import (
        TileWindow,
        iter_tiled_windows,
        resolve_band_indices,
    )
    from .vrt import (
        add_band_description_to_vrt,
        add_tag_to_vrt,
        parse_vrt_tag,
    )
    from .warp import (
        is_same_crs,
        resolve_resampling_algorithm,
        write_warped_gtiff,
        write_warped_vrt,
    )
    from .writer import TiledGeoTIFFWriter


__getattr__, __dir__ = _lazy.attach(__name__, {
    '._types': [
        'Affine',
        'BoundingBox',
        'CRS',
        'DatasetReader',
        'Resampling',
        'Window',
    ],
    '.geometry': [
        'check_raster_alignment',
        'check_raster_crs',
        'check_raster_resolution',
        'compute_overlap_bounds',
        'reproject_bounds',
        'reproject_coords',
    ],
    '.io': [
        'DatasetInfo',
        'get_info',
        'read_overview',
        'read_raster',
        'read_rasters',
        'read_window',
    ],
    '.mask': [
        'compute_valid_mask',
        'unify_nodata_mask',
    ],
    '.mosaic': ['build_vrt_mosaic'],
    '.normalize': ['normalize_image_window'],
    '.stack': ['stack_rasters'],
    '.tiling': [
        'TileWindow',
        'iter_tiled_windows',
        'resolve_band_indices',
    ],
    '.vrt': [
        'add_band_description_to_vrt',
        'add_tag_to_vrt',
        'parse_vrt_tag',
    ],
    '.warp': [
        'is_same_crs',
        'resolve_resampling_algorithm',
        'write_warped_gtiff',
        'write_warped_vrt',
    ],
    '.writer': ['TiledGeoTIFFWriter'],
})
