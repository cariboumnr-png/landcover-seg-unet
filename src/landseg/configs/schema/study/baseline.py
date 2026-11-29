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

'''Baseline study specification and catalog configuration schema.'''

# standard imports
import dataclasses
# local imports
import landseg._constants as c
import landseg.configs.schema.base as base


# ----- aliases
_field = dataclasses.field


# ----- public constants
REPRESENTATIVE_POLICIES: tuple[str, ...] = (
    'median_seed',
    'best_seed',
)
COMPARISON_CLASSES: tuple[str, ...] = c.COMPARISON_CLASSES


# ----- public dataclasses
@dataclasses.dataclass
class StudyBaselineConfig(base.BaseConfigSection):  # pylint: disable=too-many-instance-attributes
    '''Multi-seed baseline study and model catalog configuration.'''
    name: str = 'baseline_default'
    seeds: list[int] = _field(default_factory=lambda: [42, 43, 44])
    selection_metric: str = 'iou'
    evaluation_metrics: list[str] = _field(
        default_factory=lambda: ['iou', 'gem']
    )
    representative_policy: str = 'median_seed'
    comparison_class: str = 'data_baseline'
    supersedes: str | None = None
    catalog_dpath: str | None = None
    allow_dirty: bool = False
    source_sweep_study: str | None = None
    source_trial_number: int | None = None
    sweeps_dpath: str | None = None
    use_trial_schedule: bool = False

    def validate(self) -> None:
        '''Validate baseline study name, seeds, metrics, and policies.'''
        _require_non_blank_str(self.name, 'name')
        self._validate_seeds()
        _require_non_blank_str(self.selection_metric, 'selection_metric')
        self.val.require_value_from(
            self.selection_metric,
            c.SUPPORTED_STUDY_METRICS,
            str,
        )
        self._validate_evaluation_metrics()
        self.val.require_value_from(
            self.representative_policy,
            REPRESENTATIVE_POLICIES,
            str,
        )
        self.val.require_value_from(
            self.comparison_class,
            COMPARISON_CLASSES,
            str,
        )
        if self.supersedes is not None:
            _require_non_blank_str(self.supersedes, 'supersedes')
        if self.catalog_dpath is not None:
            _require_non_blank_str(self.catalog_dpath, 'catalog_dpath')
        if not isinstance(self.allow_dirty, bool):
            raise base.ConfigValidationError(
                'study.baseline.allow_dirty must be a boolean'
            )
        self._validate_promotion_fields()

    def _validate_seeds(self) -> None:
        '''Ensure `seeds` is a non-empty list of unique non-negative ints.'''
        if not isinstance(self.seeds, list) or not self.seeds:
            raise base.ConfigValidationError(
                'study.baseline.seeds must be a non-empty list of ints'
            )
        seen: set[int] = set()
        for seed in self.seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise base.ConfigValidationError(
                    'study.baseline.seeds entries must be non-negative ints'
                )
            if seed in seen:
                raise base.ConfigValidationError(
                    f'Duplicate seed {seed} in study.baseline.seeds'
                )
            seen.add(seed)

    def _validate_evaluation_metrics(self) -> None:
        '''Ensure `evaluation_metrics` has unique non-empty strings.'''
        if (
            not isinstance(self.evaluation_metrics, list)
            or not self.evaluation_metrics
        ):
            raise base.ConfigValidationError(
                'study.baseline.evaluation_metrics must be non-empty'
            )
        seen: set[str] = set()
        for metric in self.evaluation_metrics:
            cleaned = _require_non_blank_str(metric, 'evaluation_metrics')
            self.val.require_value_from(
                cleaned,
                c.SUPPORTED_STUDY_METRICS,
                str,
            )
            if cleaned in seen:
                raise base.ConfigValidationError(
                    f'Duplicate metric {cleaned!r} in evaluation_metrics'
                )
            seen.add(cleaned)

    def _validate_promotion_fields(self) -> None:
        '''Validate sweep candidate promotion fields on baseline config.'''
        if self.source_sweep_study is not None:
            _require_non_blank_str(
                self.source_sweep_study,
                'source_sweep_study',
            )
        if self.source_trial_number is not None:
            if self.source_sweep_study is None:
                raise base.ConfigValidationError(
                    'study.baseline.source_trial_number requires '
                    'study.baseline.source_sweep_study to be set'
                )
            if (
                isinstance(self.source_trial_number, bool)
                or not isinstance(self.source_trial_number, int)
                or self.source_trial_number < 0
            ):
                raise base.ConfigValidationError(
                    'study.baseline.source_trial_number must be a '
                    'non-negative int'
                )
        if self.sweeps_dpath is not None:
            _require_non_blank_str(self.sweeps_dpath, 'sweeps_dpath')
        if not isinstance(self.use_trial_schedule, bool):
            raise base.ConfigValidationError(
                'study.baseline.use_trial_schedule must be a boolean'
            )


# ----- private helpers
def _require_non_blank_str(value: object, field_name: str) -> str:
    '''Validate a non-empty non-whitespace string config field.'''
    if not isinstance(value, str) or not value.strip():
        raise base.ConfigValidationError(
            f'study.baseline.{field_name} must be a non-empty string'
        )
    return value
