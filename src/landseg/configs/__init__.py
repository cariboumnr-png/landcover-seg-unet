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
Top-level namespace for `landseg.configs`.

Exposes structured configuration schemas via lazy resolution to keep
import order simple and circular-free.

Public APIs:
    - `ConfigValidationError`: Exception raised on invalid config schemas.
    - `DataConfig`: Composite configuration for geospatial data stages.
    - `ExecutionContext`: Runtime execution and path settings.
    - `InferenceConfig`: Configuration for tiled raster inference runs.
    - `ModelsConfig`: Composite configuration for model architectures.
    - `RootConfig`: Root structured configuration schema.
    - `SessionConfig`: Composite settings for training and evaluation.
    - `StudyConfig`: Composite configuration for hyperparameter sweeps.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'ConfigValidationError',
    'DataConfig',
    'ExecutionContext',
    'InferenceConfig',
    'ModelsConfig',
    'RootConfig',
    'SessionConfig',
    'StudyConfig',
]


# for static check
if typing.TYPE_CHECKING:
    from .schema import (
        DataConfig,
        ExecutionContext,
        InferenceConfig,
        ModelsConfig,
        RootConfig,
        SessionConfig,
        StudyConfig,
    )
    from .schema.base import ConfigValidationError


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.schema': [
        'DataConfig',
        'ExecutionContext',
        'InferenceConfig',
        'ModelsConfig',
        'RootConfig',
        'SessionConfig',
        'StudyConfig',
    ],
    '.schema.base': ['ConfigValidationError'],
})
