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


# ----- public dataclasses
@dataclasses.dataclass
class StudySweepConfig(base.BaseConfigSection):  # pylint: disable=too-many-instance-attributes
    '''Study sweep hyperparameter optimization configuration.'''
    study_name: str = 'study_test'
    storage: str = 'sqlite:///optuna.db'
    preset_name: str = 'base'
    direction: str = 'maximize'
    selection_metric: str = 'iou'
    n_trials: int = 50
    seed: int = 42
    baseline_entry_id: str | None = None
    inherit_baseline: bool = True
    catalog_dpath: str | None = None
    sweeps_dpath: str | None = None

    def validate(self) -> None:
        '''Validate sweep identity, direction, preset, and linkage.'''
        _require_non_blank_str(self.study_name, 'study_name')
        _require_non_blank_str(self.storage, 'storage')
        self.val.require_value_from(self.preset_name, c.SWEEP_PRESETS, str)
        self.val.require_value_from(
            self.direction,
            ['minimize', 'maximize'],
            str,
        )
        cleaned_metric = _require_non_blank_str(
            self.selection_metric,
            'selection_metric',
        )
        self.val.require_value_from(
            cleaned_metric,
            c.SUPPORTED_STUDY_METRICS,
            str,
        )
        self.val.require_numeric_min(self.n_trials, 1, int)
        self.val.require_numeric_min(self.seed, 0, int)
        if self.baseline_entry_id is not None:
            _require_non_blank_str(
                self.baseline_entry_id,
                'baseline_entry_id',
            )
        if not isinstance(self.inherit_baseline, bool):
            raise base.ConfigValidationError(
                'study.sweep.inherit_baseline must be a boolean'
            )
        if self.catalog_dpath is not None:
            _require_non_blank_str(self.catalog_dpath, 'catalog_dpath')
        if self.sweeps_dpath is not None:
            _require_non_blank_str(self.sweeps_dpath, 'sweeps_dpath')


# ----- private helpers
def _require_non_blank_str(value: object, field_name: str) -> str:
    '''Validate a non-empty non-whitespace string config field.'''
    if not isinstance(value, str) or not value.strip():
        raise base.ConfigValidationError(
            f'study.sweep.{field_name} must be a non-empty string'
        )
    return value
