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
Overlap-tiled raster window streaming and band resolution utilities.

Public APIs:
    - `TileWindow`: Normalized raster tile window and validity mask.
    - `iter_tiled_windows`: Stream row-ordered overlapping tile windows.
    - `resolve_band_indices`: Resolve 1-based band indices for reading.
'''

# standard imports
import dataclasses
import pathlib
import typing
# third-party imports
import numpy
import rasterio.windows
# local imports
import landseg.geopipe.rasters._types as t
import landseg.geopipe.rasters.geometry as geometry
import landseg.geopipe.rasters.io as io
import landseg.geopipe.rasters.mask as mask
import landseg.geopipe.rasters.normalize as normalize


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class TileWindow:
    '''Single normalized tiled inference window and validity mask.'''
    row_off: int
    col_off: int
    valid_h: int
    valid_w: int
    patch: numpy.ndarray
    valid_mask: numpy.ndarray


# ----- public functions
def resolve_band_indices(
    info: io.DatasetInfo,
    *,
    band_map: typing.Mapping[str, int] | None = None,
    band_order: typing.Sequence[str] | None = None,
) -> list[int]:
    '''
    Resolve 1-based rasterio band indices matching target band order.

    Args:
        info:
            Structural metadata for the input raster dataset.
        band_map:
            Optional training-time `{band_name: channel_idx}` mapping.
        band_order:
            Optional explicit ordered list of band names overriding
            `band_map`.

    Returns:
        list[int]:
            Ordered 1-based band indices for `DatasetReader.read`.

    Raises:
        ValueError:
            If requested bands are missing from the input raster.
    '''
    if band_order is not None:
        if band_map is not None and len(band_order) != len(band_map):
            raise ValueError(
                f'band_order length ({len(band_order)}) does not match '
                f'model band_map channel count ({len(band_map)})'
            )
        return _match_named_bands(info.band_map, band_order)

    if band_map is not None:
        requested = [
            name for name, _ in sorted(band_map.items(), key=lambda kv: kv[1])
        ]
        src_bands = info.band_map
        normalized_req = [name.strip().lower() for name in requested]
        if all(name in src_bands for name in normalized_req):
            return [src_bands[name] + 1 for name in normalized_req]
        no_descriptions = all(
            not (desc and desc.strip()) for desc in info.descriptions
        )
        if no_descriptions and info.count == len(band_map):
            return list(range(1, info.count + 1))
        missing = [name for name in normalized_req if name not in src_bands]
        raise ValueError(
            f'Input raster is missing required bands: {missing}; '
            f'available: {sorted(src_bands.keys())}'
        )

    return list(range(1, info.count + 1))


def iter_tiled_windows(  # pylint: disable=too-many-arguments,too-many-locals
    raster_path: str | pathlib.Path,
    *,
    patch_size: int,
    overlap: int = 0,
    valid_mask_path: str | pathlib.Path | None = None,
    band_map: typing.Mapping[str, int] | None = None,
    band_order: typing.Sequence[str] | None = None,
    band_stats: (
        typing.Mapping[str, typing.Mapping[str, typing.Any]] | None
    ) = None,
) -> typing.Iterator[TileWindow]:
    '''
    Stream row-ordered overlapping tile windows from an input raster.

    Applies band reordering, nodata and non-finite validity masking,
    optional external mask intersection, optional per-band z-score
    normalization, and right/bottom edge padding when raster dimensions
    are smaller than `patch_size`.

    Args:
        raster_path:
            Filesystem path to the input multi-band raster.
        patch_size:
            Square window side length in pixels.
        overlap:
            Overlap between adjacent windows in pixels.
        valid_mask_path:
            Optional aligned single-band mask raster (`> 0` is valid).
        band_map:
            Optional training-time `{band_name: channel_idx}` mapping.
        band_order:
            Optional explicit band-name ordering override.
        band_stats:
            Optional per-band statistics for `normalize_image_window`.

    Yields:
        TileWindow:
            Normalized tile patch `(C, patch_size, patch_size)` and
            unpadded validity mask `(valid_h, valid_w)`.

    Raises:
        ValueError:
            If tiling parameters or mask raster geometry are invalid.
    '''
    if patch_size < 1:
        raise ValueError(f'patch_size must be >= 1, got {patch_size}')
    if overlap < 0 or overlap >= patch_size:
        raise ValueError(
            f'overlap must satisfy 0 <= overlap < patch_size ({patch_size}), '
            f'got {overlap}'
        )
    stride = patch_size - overlap

    with io.read_rasters(raster_path, valid_mask_path) as (src, mask_rd):
        assert src is not None
        info = io.get_info(src)
        if mask_rd is not None:
            geometry.check_raster_alignment(
                src,
                mask_rd,
                label='valid_mask',
            )
        indices = resolve_band_indices(
            info,
            band_map=band_map,
            band_order=band_order,
        )
        row_offsets = _compute_tile_offsets(src.height, patch_size, stride)
        col_offsets = _compute_tile_offsets(src.width, patch_size, stride)

        win_cls: typing.Any = rasterio.windows.Window
        for row_off in row_offsets:
            valid_h = min(patch_size, src.height - row_off)
            for col_off in col_offsets:
                valid_w = min(patch_size, src.width - col_off)
                win = win_cls(col_off, row_off, valid_w, valid_h)
                yield _read_tile_window(
                    src=src,
                    mask_rd=mask_rd,
                    indices=indices,
                    win=win,
                    patch_size=patch_size,
                    band_stats=band_stats,
                )


# ----- private helpers
def _match_named_bands(
    src_bands: typing.Mapping[str, int],
    requested: typing.Sequence[str],
) -> list[int]:
    '''Match requested band names to 1-based rasterio band indices.'''
    normalized = [name.strip().lower() for name in requested]
    missing = [name for name in normalized if name not in src_bands]
    if missing:
        raise ValueError(
            f'Requested band_order missing from raster: {missing}; '
            f'available: {sorted(src_bands.keys())}'
        )
    return [src_bands[name] + 1 for name in normalized]


def _compute_tile_offsets(
    length: int,
    patch_size: int,
    stride: int,
) -> list[int]:
    '''Compute sorted window start offsets covering `[0, length)` fully.'''
    if length <= patch_size:
        return [0]
    offsets: list[int] = []
    pos = 0
    while pos + patch_size < length:
        offsets.append(pos)
        pos += stride
    offsets.append(length - patch_size)
    return offsets


def _read_tile_window(  # pylint: disable=too-many-arguments
    *,
    src: t.DatasetReader,
    mask_rd: t.DatasetReader | None,
    indices: list[int],
    win: rasterio.windows.Window,
    patch_size: int,
    band_stats: (
        typing.Mapping[str, typing.Mapping[str, typing.Any]] | None
    ),
) -> TileWindow:
    '''Read, mask, normalize, and edge-pad a single raster window.'''
    raw = io.read_window(src, win, indexes=indices)
    valid_mask = mask.compute_valid_mask(
        raw,
        [
            (src.nodatavals or (src.nodata,) * src.count)[b - 1]
            for b in indices
        ],
    )
    if mask_rd is not None:
        valid_mask &= io.read_window(mask_rd, win, indexes=1) > 0

    if band_stats is not None:
        norm = normalize.normalize_image_window(raw, valid_mask, band_stats)
    else:
        norm = raw.astype(numpy.float32, copy=True)
        norm[:, ~valid_mask] = 0.0

    valid_h, valid_w = int(win.height), int(win.width)
    pad_h = patch_size - valid_h
    pad_w = patch_size - valid_w
    if pad_h > 0 or pad_w > 0:
        patch = numpy.pad(
            norm,
            ((0, 0), (0, pad_h), (0, pad_w)),
            mode='edge',
        )
    else:
        patch = norm

    return TileWindow(
        row_off=int(win.row_off),
        col_off=int(win.col_off),
        valid_h=valid_h,
        valid_w=valid_w,
        patch=patch,
        valid_mask=valid_mask,
    )
