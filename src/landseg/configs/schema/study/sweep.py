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

'''Study sweep hyperparameter optimization configuration.'''

# standard imports
import dataclasses
# local imports
import landseg._constants as c
import landseg.configs.schema.base as base


@dataclasses.dataclass
class StudySweepConfig(base.BaseConfigSection):
    '''Study sweep hyperparameter optimization configuration.'''
    study_name: str = 'study_test'
    storage: str = 'sqlite:///optuna.db'
    preset_name: str = 'base'
    direction: str = 'maximize'
    selection_metric: str = 'iou'
    n_trials: int = 50
    seed: int = 42

    def validate(self) -> None:
        '''Validate sweep identity, direction, preset, and bounds.'''
        self.val.require_string(self.study_name)
        self.val.require_string(self.storage)
        self.val.require_value_from(self.preset_name, c.SWEEP_PRESETS, str)
        self.val.require_value_from(
            self.direction,
            ['minimize', 'maximize'],
            str,
        )
        try:
            cleaned = self.val.require_string(self.selection_metric).strip()
        except (TypeError, ValueError) as err:
            raise base.ConfigValidationError(
                'study.sweep.selection_metric must be a non-empty string'
            ) from err
        if not cleaned:
            raise base.ConfigValidationError(
                'study.sweep.selection_metric must be a non-empty string'
            )
        self.val.require_numeric_min(self.n_trials, 1, int)
        self.val.require_numeric_min(self.seed, 0, int)
