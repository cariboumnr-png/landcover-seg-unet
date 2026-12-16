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
External format export utilities for canonical world grid layouts.

Provides serialization helpers translating `GridLayout` tile windows
into standard vector formats (GeoJSON) for external GIS inspection.

Public APIs:
    - `grid_to_geojson`: Serialize `GridLayout` to RFC 7946 GeoJSON.
'''

# standard imports
import typing
# local imports
import landseg.geopipe.core as geo_core
import landseg.geopipe.rasters as rasters


# ----- public functions
def grid_to_geojson(
    layout: geo_core.GridLayout,
    *,
    dst_crs: str = 'EPSG:4326',
    precision: int = 6,
) -> dict[str, typing.Any]:
    '''
    Serialize a `GridLayout` into an RFC 7946 GeoJSON FeatureCollection.

    Each tile window is emitted as a closed counter-clockwise polygon
    reprojected to `dst_crs` (defaulting to `'EPSG:4326'` for external
    GIS viewers) with pixel coordinate and native-bound metadata
    properties.

    Args:
        layout:
            Canonical world grid layout instance to serialize.
        dst_crs:
            Target coordinate reference system for output geometries
            (default `'EPSG:4326'`).
        precision:
            Decimal places used to round reprojected coordinates.

    Returns:
        dict[str, typing.Any]:
            GeoJSON `FeatureCollection` dictionary ready for JSON
            serialization.
    '''
    items = sorted(layout.items())
    bounds_list, xs, ys = _collect_tile_bounds_and_corners(
        items,
        layout.transform,
    )
    out_xs, out_ys = rasters.reproject_coords(xs, ys, layout.crs, dst_crs)
    features = [
        _build_geojson_feature(
            tile_xy=entry[0][0],
            window=entry[0][1],
            tile_size=layout.tile_size,
            native_bounds=entry[1],
            ring_xs=out_xs[4 * idx:4 * idx + 4],
            ring_ys=out_ys[4 * idx:4 * idx + 4],
            precision=precision,
        )
        for idx, entry in enumerate(zip(items, bounds_list))
    ]

    return {
        'type': 'FeatureCollection',
        'properties': {
            'gid': layout.gid,
            'crs': layout.crs,
            'dst_crs': dst_crs,
            'origin': list(layout.origin),
            'pixel_size': list(layout.pixel_size),
            'tile_size': list(layout.tile_size),
            'tile_stride': list(layout.tile_stride),
            'extent_px': list(layout.extent),
            'total_tiles': len(layout),
        },
        'features': features,
    }


# ----- private helpers
def _collect_tile_bounds_and_corners(
    items: list[tuple[tuple[int, int], rasters.Window]],
    transform: rasters.Affine,
) -> tuple[
    list[tuple[float, float, float, float]],
    list[float],
    list[float],
]:
    '''Collect native tile bounds and flat corner coordinate lists.'''
    bounds_list: list[tuple[float, float, float, float]] = []
    xs: list[float] = []
    ys: list[float] = []
    for _, window in items:
        left, top = transform @ (window.col_off, window.row_off)
        right, bottom = transform @ (
            window.col_off + window.width,
            window.row_off + window.height,
        )
        bounds_list.append((left, bottom, right, top))
        xs.extend((left, right, right, left))
        ys.extend((bottom, bottom, top, top))
    return bounds_list, xs, ys


def _build_geojson_feature(
    *,
    tile_xy: tuple[int, int],
    window: rasters.Window,
    tile_size: tuple[int, int],
    native_bounds: tuple[float, float, float, float],
    ring_xs: list[float],
    ring_ys: list[float],
    precision: int,
) -> dict[str, typing.Any]:
    '''Build one GeoJSON Polygon feature dictionary for a grid tile.'''
    x, y = tile_xy
    tile_id = geo_core.xy_name(tile_xy)
    ring = [
        [round(lon, precision), round(lat, precision)]
        for lon, lat in zip(ring_xs, ring_ys)
    ]
    ring.append(list(ring[0]))
    return {
        'type': 'Feature',
        'id': tile_id,
        'geometry': {
            'type': 'Polygon',
            'coordinates': [ring],
        },
        'properties': {
            'tile_id': tile_id,
            'x_px': x,
            'y_px': y,
            'col_off': int(window.col_off),
            'row_off': int(window.row_off),
            'width_px': int(window.width),
            'height_px': int(window.height),
            'is_base_tile': bool(
                x % tile_size[1] == 0 and y % tile_size[0] == 0
            ),
            'native_bounds': [float(v) for v in native_bounds],
        },
    }
