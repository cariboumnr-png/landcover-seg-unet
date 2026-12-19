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
Top-level namespace for `landseg.adapters.api`.

Exposes selected public symbols via lazy resolution to keep import
order simple and circular-free.

Public APIs:
    - `DataHarmonizationConfigurator`: Configurator for harmonization.
    - `DataIngestionConfigurator`: Configurator for data ingestion.
    - `DataPreparationConfigurator`: Configurator for data preparation.
    - `ModelPredictConfigurator`: Configurator for tiled predictions.
    - `StudyBaselineConfigurator`: Configurator for baseline studies.
    - `StudySweepConfigurator`: Configurator for study sweeps.
    - `TrainingSessionConfigurator`: Configurator for training sessions.
    - `WorldGridConfigurator`: Configurator for world grid generation.
    - `run`: Run execution pipeline with resolved configuration.
    - `run_experiment`: Run full experiment lifecycle.
    - `run_intake`: Run continuous intake workflow.
    - `run_preflight`: Run pre-flight diagnostic validation checks.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'DataHarmonizationConfigurator',
    'DataIngestionConfigurator',
    'DataPreparationConfigurator',
    'ModelPredictConfigurator',
    'StudyBaselineConfigurator',
    'StudySweepConfigurator',
    'TrainingSessionConfigurator',
    'WorldGridConfigurator',
    'run',
    'run_experiment',
    'run_intake',
    'run_preflight',
]


# for static check
if typing.TYPE_CHECKING:
    from .api import (
        run,
        run_experiment,
        run_intake,
        run_preflight,
    )
    from .configurators import (
        DataHarmonizationConfigurator,
        DataIngestionConfigurator,
        DataPreparationConfigurator,
        ModelPredictConfigurator,
        StudyBaselineConfigurator,
        StudySweepConfigurator,
        TrainingSessionConfigurator,
        WorldGridConfigurator,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.api': [
        'run',
        'run_experiment',
        'run_intake',
        'run_preflight',
    ],
    '.configurators': [
        'DataHarmonizationConfigurator',
        'DataIngestionConfigurator',
        'DataPreparationConfigurator',
        'ModelPredictConfigurator',
        'StudyBaselineConfigurator',
        'StudySweepConfigurator',
        'TrainingSessionConfigurator',
        'WorldGridConfigurator',
    ],
})
