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
Spatial blend weight kernels for overlap-tiled inference.

Public APIs:
    - `build_blend_window`: Build 2D float32 spatial weight kernel.
'''

# standard imports
import math
# third-party imports
import numpy
# local imports
import landseg._constants as c

# ----- private constants
_BLEND_MODES = frozenset(c.PREDICTION_BLEND_MODES)
_WEIGHT_FLOOR: float = 1e-4


# ----- public functions
def build_blend_window(
    patch_size: int,
    overlap: int = 0,
    mode: str = 'hann',
) -> numpy.ndarray:
    '''
    Build a 2D `float32` blending weight window for tiled inference.

    Single-coverage border pixels retain a strictly positive floor
    (`1e-4`) so weighted normalization never divides by zero.

    Args:
        patch_size:
            Square tile side length in pixels.
        overlap:
            Overlap width between adjacent tiles in pixels.
        mode:
            Blending kernel (`'hann'`, `'cosine'`, or `'center_crop'`).

    Returns:
        numpy.ndarray:
            2D `float32` weight array of shape `(patch_size, patch_size)`.

    Raises:
        ValueError:
            If `patch_size`, `overlap`, or `mode` is invalid.
    '''
    if patch_size < 1:
        raise ValueError(f'patch_size must be >= 1, got {patch_size}')
    if overlap < 0 or overlap >= patch_size:
        raise ValueError(
            f'overlap must satisfy 0 <= overlap < patch_size ({patch_size}), '
            f'got {overlap}'
        )
    mode_norm = mode.strip().lower()
    if mode_norm not in _BLEND_MODES:
        raise ValueError(
            f'Unsupported blend mode {mode!r}; '
            f'allowed: {sorted(_BLEND_MODES)}'
        )

    if overlap == 0:
        return numpy.ones((patch_size, patch_size), dtype=numpy.float32)

    if mode_norm == 'center_crop':
        return _center_crop_window(patch_size, overlap)

    idx = numpy.arange(patch_size, dtype=numpy.float32) + 0.5
    if mode_norm == 'hann':
        weights_1d = 0.5 * (1.0 - numpy.cos((2.0 * math.pi * idx) / patch_size))
    else:
        weights_1d = numpy.sin((math.pi * idx) / patch_size)

    window = numpy.outer(weights_1d, weights_1d).astype(numpy.float32)
    return numpy.maximum(window, numpy.float32(_WEIGHT_FLOOR))


# ----- private helpers
def _center_crop_window(patch_size: int, overlap: int) -> numpy.ndarray:
    '''Build flat interior weight mask with floor in overlap margins.'''
    margin = overlap // 2
    if margin <= 0 or 2 * margin >= patch_size:
        return numpy.ones((patch_size, patch_size), dtype=numpy.float32)
    window = numpy.full(
        (patch_size, patch_size),
        _WEIGHT_FLOOR,
        dtype=numpy.float32,
    )
    window[margin:patch_size - margin, margin:patch_size - margin] = 1.0
    return window
