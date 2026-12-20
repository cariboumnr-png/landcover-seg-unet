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
Top-level namespace for `landseg.inference`.

Exposes strip-bounded overlap-blended tiled inference engines, runners,
protocols, and blend window builders via lazy resolution.

Public APIs:
    - `InferenceConfigShape`: Protocol for tiled inference parameters.
    - `StripPrediction`: Finalized horizontal prediction strip container.
    - `TileWindowLike`: Protocol for normalized sliding-window tiles.
    - `TiledInferenceEngine`: Batched overlap-blended inference engine.
    - `TiledInferencer`: Streaming runner over `TiledInferenceEngine`.
    - `build_blend_window`: Build 2D float32 spatial weight kernel.
    - `build_inferencer`: Construct configured `TiledInferencer`.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'InferenceConfigShape',
    'StripPrediction',
    'TileWindowLike',
    'TiledInferenceEngine',
    'TiledInferencer',
    'build_blend_window',
    'build_inferencer',
]


# for static check
if typing.TYPE_CHECKING:
    from .blending import build_blend_window
    from .protocols import (
        InferenceConfigShape,
        TileWindowLike,
    )
    from .runner import (
        TiledInferencer,
        build_inferencer,
    )
    from .tiled import (
        StripPrediction,
        TiledInferenceEngine,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.blending': ['build_blend_window'],
    '.protocols': [
        'InferenceConfigShape',
        'TileWindowLike',
    ],
    '.runner': [
        'TiledInferencer',
        'build_inferencer',
    ],
    '.tiled': [
        'StripPrediction',
        'TiledInferenceEngine',
    ],
})
