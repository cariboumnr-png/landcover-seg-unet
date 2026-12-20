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
Structural protocols for tiled production inference.

Decouples `landseg.inference` from concrete geospatial window DTOs and
configuration dataclasses while keeping `inference` free of `geopipe`
and `configs` imports.

Public APIs:
    - `InferenceConfigShape`: Protocol for tiled inference parameters.
    - `TileWindowLike`: Protocol for normalized sliding-window tiles.
'''

# standard imports
import typing
# third-party imports
import numpy


# ----- public types
# pylint: disable=missing-function-docstring
class TileWindowLike(typing.Protocol):
    '''Structural contract for one normalized sliding-window tile.'''
    @property
    def row_off(self) -> int: ...
    @property
    def col_off(self) -> int: ...
    @property
    def valid_h(self) -> int: ...
    @property
    def valid_w(self) -> int: ...
    @property
    def patch(self) -> numpy.ndarray: ...
    @property
    def valid_mask(self) -> numpy.ndarray: ...


class InferenceConfigShape(typing.Protocol):
    '''Structural contract for tiled inference runtime settings.'''
    @property
    def device(self) -> str: ...
    @property
    def patch_size(self) -> int: ...
    @property
    def overlap(self) -> int: ...
    @property
    def blend_mode(self) -> str: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def use_amp(self) -> bool: ...
    @property
    def heads(self) -> list[str] | None: ...
    @property
    def class_index_offset(self) -> int: ...
    @property
    def nodata_value(self) -> int: ...
    @property
    def export_confidence(self) -> bool: ...
    @property
    def export_entropy(self) -> bool: ...
# pylint: enable=missing-function-docstring
