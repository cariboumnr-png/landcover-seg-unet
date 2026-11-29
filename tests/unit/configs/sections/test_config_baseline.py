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
    'kwargs',
    [
        {'name': ''},
        {'name': '   '},
        {'seeds': []},
        {'seeds': [-1]},
        {'seeds': [True]},
        {'seeds': [42, 42]},
        {'selection_metric': ''},
        {'selection_metric': 'accuracy'},
        {'evaluation_metrics': []},
        {'evaluation_metrics': ['iou', 'iou']},
        {'evaluation_metrics': ['']},
        {'evaluation_metrics': ['iou', 'accuracy']},
        {'representative_policy': 'worst_seed'},
        {'comparison_class': 'experimental'},
        {'supersedes': '   '},
        {'catalog_dpath': ''},
        {'allow_dirty': 'yes'},
        {'source_sweep_study': ''},
        {'source_sweep_study': '   '},
        {'source_trial_number': 2},
        {'source_sweep_study': 'sweep_v1', 'source_trial_number': -1},
        {'source_sweep_study': 'sweep_v1', 'source_trial_number': True},
        {'sweeps_dpath': ''},
        {'use_trial_schedule': 'false'},
    ],
)
def test_study_baseline_config_rejects_invalid_fields(kwargs: dict):
    '''
    Given: `StudyBaselineConfig` mutated with an invalid field value.
    When: Calling `validate()`.
    Then: Raise `ConfigValidationError`.
    '''
    cfg = baseline.StudyBaselineConfig(**kwargs)
    with pytest.raises(base.ConfigValidationError):
        cfg.validate()
