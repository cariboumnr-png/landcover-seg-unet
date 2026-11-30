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

'''Unit tests for `landseg.configs.schema.study`.'''

# third-party imports
import pytest
# local imports
import landseg._constants as c
import landseg.configs.schema.base as base
import landseg.configs.schema.study as study
import landseg.configs.schema.study.architecture as architecture
import landseg.configs.schema.study.objectives as objectives
import landseg.configs.schema.study.optimization as optimization
import landseg.configs.schema.study.sweep as sweep


# ----- `StudyConfig` tests
def test_study_config_default_instantiation():
    '''
    Given: Default `StudyConfig` instantiation parameters.
    When: Instantiating `StudyConfig` without arguments.
    Then: Initialize sub-objects and hyperparameter search space tuples.
    '''
    cfg = study.StudyConfig()

    assert isinstance(cfg.optimization, optimization.OptimizationSearchConfig)
    assert isinstance(cfg.architecture, architecture.ArchitectureSearchConfig)
    assert isinstance(cfg.objectives, objectives.ObjectivesSearchConfig)
    assert isinstance(cfg.sweep, sweep.StudySweepConfig)

    # range definitions
    assert cfg.optimization.base.learning_rate == (1e-5, 1e-1)
    assert cfg.optimization.optimizer.weight_decay == (1e-6, 1e-2)
    assert cfg.architecture.architecture.model_body == architecture.MODEL_BODIES
    assert cfg.architecture.architecture.bottleneck == architecture.BOTTLENECKS


def test_study_config_custom_objective():
    '''
    Given: A custom `ArchitectureSearchSpace` search space definition.
    When: Passing custom architecture to `StudyConfig`.
    Then: Store specified model bodies and base channel choices.
    '''
    custom_arch_space = architecture.Architecture(
        model_body=['unet'],
        base_channel=(32, 64, 32),
    )
    custom_arch = architecture.ArchitectureSearchConfig(
        architecture=custom_arch_space
    )
    cfg = study.StudyConfig(architecture=custom_arch)

    assert cfg.architecture.architecture.model_body == ['unet']
    assert cfg.architecture.architecture.base_channel == (32, 64, 32)


@pytest.mark.parametrize('preset_name', c.SWEEP_PRESETS)
def test_study_sweep_config_accepts_registered_presets(preset_name: str):
    '''
    Given: A preset name declared in `c.SWEEP_PRESETS`.
    When: Validating `StudySweepConfig` with that preset.
    Then: Validation succeeds without raising.
    '''
    cfg = sweep.StudySweepConfig(preset_name=preset_name)
    cfg.validate()


def test_study_sweep_config_rejects_unknown_preset():
    '''
    Given: A `StudySweepConfig` with an unrecognized preset name.
    When: Calling `StudySweepConfig.validate()`.
    Then: Raise `ConfigValidationError`.
    '''
    cfg = sweep.StudySweepConfig(preset_name='non_existent_preset')
    with pytest.raises(base.ConfigValidationError):
        cfg.validate()


def test_study_sweep_config_validates_selection_metric():
    '''
    Given: Default or invalid `selection_metric` in `StudySweepConfig`.
    When: Calling `StudySweepConfig.validate()`.
    Then: Default to `'iou'` and reject empty or unsupported metrics.
    '''
    default_cfg = sweep.StudySweepConfig()
    assert default_cfg.selection_metric == 'iou'
    assert default_cfg.baseline_entry_id is None
    assert default_cfg.inherit_baseline is True
    assert default_cfg.catalog_dpath is None
    assert default_cfg.sweeps_dpath is None
    default_cfg.validate()

    for bad_metric in ('', '   ', 'accuracy'):
        bad_cfg = sweep.StudySweepConfig(selection_metric=bad_metric)
        with pytest.raises(base.ConfigValidationError):
            bad_cfg.validate()


@pytest.mark.parametrize(
    ('kwargs', 'exc_type'),
    [
        ({'study_name': ''}, ValueError),
        ({'study_name': 123}, TypeError),
        ({'storage': ''}, ValueError),
        ({'baseline_entry_id': ''}, ValueError),
        ({'baseline_entry_id': 99}, TypeError),
        ({'inherit_baseline': 'yes'}, base.ConfigValidationError),
        ({'catalog_dpath': ''}, ValueError),
        ({'sweeps_dpath': ''}, ValueError),
    ],
)
def test_study_sweep_config_rejects_invalid_linkage_fields(
    kwargs: dict,
    exc_type: type[Exception],
):
    '''
    Given: `StudySweepConfig` mutated with invalid linkage fields.
    When: Calling `StudySweepConfig.validate()`.
    Then: Raise the corresponding `validator` exception.
    '''
    cfg = sweep.StudySweepConfig(**kwargs)
    with pytest.raises(exc_type):
        cfg.validate()
