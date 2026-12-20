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
Shared per-band raster normalization utilities.

Provides the single authoritative normalization kernel shared between
`geopipe.prepare.materialize` and tiled raster inference so training
and serving apply identical mean/std scaling and nodata handling.

Public APIs:
    - `normalize_image_window`: Normalize 3D `(C, H, W)` image array.
'''

# standard imports
import typing
# third-party imports
import numpy
# local imports
import landseg.runtime as runtime


# ----- public functions
def normalize_image_window(
    raw_image_arr: numpy.ndarray,
    valid_mask: numpy.ndarray,
    global_stats: typing.Mapping[str, typing.Mapping[str, typing.Any]],
    *,
    band_keys: typing.Sequence[str] | None = None,
) -> numpy.ndarray:
    '''
    Apply per-band z-score normalization using global band statistics.

    Invalid pixels (`~valid_mask`) are substituted with each band's
    `current_mean` prior to scaling so they normalize to `0.0`. Bands
    with `std == 0.0` are guarded with divisor `1.0`.

    Args:
        raw_image_arr:
            3D input raster array of shape `(C, H, W)`.
        valid_mask:
            2D boolean validity mask matching `(H, W)`.
        global_stats:
            Mapping from band key (default `'band_<i>'`) to statistics
            dict containing finite `'current_mean'` and non-negative
            `'std'`.
        band_keys:
            Optional ordered sequence of keys matching channel axis `C`.

    Returns:
        numpy.ndarray:
            Normalized `float32` array of shape `(C, H, W)`.

    Raises:
        ValueError:
            If input shapes or `band_keys` length are incompatible.
        KeyError:
            If a required band key is missing from `global_stats`.
    '''
    if raw_image_arr.ndim != 3:
        raise ValueError(
            f'Expected 3D image array [C, H, W], got shape '
            f'{raw_image_arr.shape}'
        )
    if valid_mask.shape != raw_image_arr.shape[-2:]:
        raise ValueError(
            f'valid_mask shape {valid_mask.shape} does not match '
            f'image spatial dimensions {raw_image_arr.shape[-2:]}'
        )
    num_channels = raw_image_arr.shape[0]
    if band_keys is not None and len(band_keys) != num_channels:
        raise ValueError(
            f'Expected {num_channels} band_keys, got {len(band_keys)}'
        )

    val = runtime.validator
    val.require_mapping(global_stats)
    image_normalized = numpy.empty(raw_image_arr.shape, dtype=numpy.float32)

    for i in range(num_channels):
        band_key = band_keys[i] if band_keys is not None else f'band_{i}'
        if band_key not in global_stats:
            raise KeyError(
                f'Missing statistics for "{band_key}" in global_stats'
            )
        stats = val.require_mapping(global_stats[band_key])
        g_mean = float(val.require_finite(stats['current_mean'], float))
        raw_std = float(val.require_numeric_min(
            stats['std'],
            0.0,
            float,
            finite=True,
        ))
        g_std = raw_std if raw_std > 0.0 else 1.0

        img_band = raw_image_arr[i].astype(numpy.float32, copy=False)
        img_band = numpy.where(valid_mask, img_band, g_mean)
        image_normalized[i] = (img_band - g_mean) / g_std

    return image_normalized
