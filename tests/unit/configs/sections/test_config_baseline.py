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

'''Unit tests for `landseg.configs.schema.study.baseline`.'''

# third-party imports
import pytest
# local imports
import landseg.configs.schema.base as base
import landseg.configs.schema.study as study
import landseg.configs.schema.study.baseline as baseline


def test_study_baseline_config_defaults_validate():
    '''
    Given: Default `StudyBaselineConfig` via `StudyConfig`.
    When: Validating defaults.
    Then: Defaults match ADR-0071 baseline settings and pass validation.
    '''
    cfg = study.StudyConfig().baseline
    cfg.validate()
    assert cfg.name == 'baseline_default'
    assert cfg.seeds == [42, 43, 44]
    assert cfg.selection_metric == 'iou'
    assert cfg.evaluation_metrics == ['iou', 'gem']
    assert cfg.representative_policy == 'median_seed'
    assert cfg.comparison_class == 'data_baseline'
    assert cfg.supersedes is None
    assert cfg.catalog_dpath is None
    assert cfg.allow_dirty is False
    assert cfg.source_sweep_study is None
    assert cfg.source_trial_number is None
    assert cfg.sweeps_dpath is None
    assert cfg.use_trial_schedule is False

    promo = baseline.StudyBaselineConfig(
        comparison_class='tuning_experiment',
        source_sweep_study='sweep_v1',
        source_trial_number=0,
        sweeps_dpath='./experiment/artifacts/sweeps',
        use_trial_schedule=True,
    )
    promo.validate()


@pytest.mark.parametrize(
    ('kwargs', 'exc_type'),
    [
        ({'name': ''}, ValueError),
        ({'name': 123}, TypeError),
        ({'seeds': []}, base.ConfigValidationError),
        ({'seeds': [-1]}, base.ConfigValidationError),
        ({'seeds': [True]}, base.ConfigValidationError),
        ({'seeds': [42, 42]}, base.ConfigValidationError),
        ({'selection_metric': ''}, base.ConfigValidationError),
        ({'selection_metric': 'accuracy'}, base.ConfigValidationError),
        ({'evaluation_metrics': []}, base.ConfigValidationError),
        ({'evaluation_metrics': ['iou', 'iou']}, base.ConfigValidationError),
        ({'evaluation_metrics': ['']}, base.ConfigValidationError),
        (
            {'evaluation_metrics': ['iou', 'accuracy']},
            base.ConfigValidationError,
        ),
        ({'representative_policy': 'worst_seed'}, base.ConfigValidationError),
        ({'comparison_class': 'experimental'}, base.ConfigValidationError),
        ({'supersedes': ''}, ValueError),
        ({'catalog_dpath': ''}, ValueError),
        ({'allow_dirty': 'yes'}, base.ConfigValidationError),
        ({'source_sweep_study': ''}, ValueError),
        ({'source_sweep_study': 42}, TypeError),
        ({'source_trial_number': 2}, base.ConfigValidationError),
        (
            {'source_sweep_study': 'sweep_v1', 'source_trial_number': -1},
            base.ConfigValidationError,
        ),
        (
            {'source_sweep_study': 'sweep_v1', 'source_trial_number': True},
            base.ConfigValidationError,
        ),
        ({'sweeps_dpath': ''}, ValueError),
        ({'use_trial_schedule': 'false'}, base.ConfigValidationError),
    ],
)
def test_study_baseline_config_rejects_invalid_fields(
    kwargs: dict,
    exc_type: type[Exception],
):
    '''
    Given: `StudyBaselineConfig` mutated with an invalid field value.
    When: Calling `validate()`.
    Then: Raise the corresponding `validator` exception.
    '''
    cfg = baseline.StudyBaselineConfig(**kwargs)
    with pytest.raises(exc_type):
        cfg.validate()
