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

'''Unit tests for `landseg.configs.schema.session`.'''

# third-party imports
import pytest
# local imports
import landseg.configs.schema.base as base
import landseg.configs.schema.session as session_mod
import landseg.configs.schema.session.dataloader as dataloader_sec
import landseg.configs.schema.session.engine as engine_sec
import landseg.configs.schema.session.evaluation as eval_sec
import landseg.configs.schema.session.orchestration as orchestration_sec


# ----- `SessionConfig` tests
def test_session_config_defaults_and_validation():
    '''
    Given: Default `SessionConfig` instance in continuous mode.
    When: Setting single phase epochs and `seed` and calling
        `validate()`.
    Then: Validate default data loader and learning rate settings.
    '''
    session = session_mod.SessionConfig()
    session.seed = 42
    session.orchestration.single_phase.num_epochs = 10
    session.validate()

    assert session.mode == 'continuous'
    assert session.seed == 42
    assert session.deterministic is False
    assert session.dataloader.patch_size == 128
    assert session.dataloader.batch_size == 16
    assert session.engine_optim.lr == 1e-4


def test_session_config_curriculum_mode_validation():
    '''
    Given: A `SessionConfig` configured in curriculum mode.
    When: `SessionConfig.validate()` runs before/after schema setup.
    Then: Enforce early stop flags and require non-single schemas.
    '''
    session = session_mod.SessionConfig(mode='curriculum', seed=42)
    # post_init should set allow_early_stop to False for curriculum
    assert session.orchestration.monitor.allow_early_stop is False

    # curriculum mode requires non-single schema
    with pytest.raises(ValueError, match='must not be "single"'):
        session.validate()

    # set valid curriculum schema and epoch count
    session.orchestration.curriculum.schema = 'baseline'
    session.orchestration.curriculum.baseline.phases[0].num_epochs = 10
    session.validate()


def test_session_config_invalid_mode():
    '''
    Given: A `SessionConfig` with an unrecognized mode string.
    When: `SessionConfig.validate()` is executed.
    Then: Raise a ValueError indicating invalid execution mode.
    '''
    session = session_mod.SessionConfig(mode='invalid_mode', seed=42)
    with pytest.raises(ValueError, match='Invalid mode: invalid_mode'):
        session.validate()


@pytest.mark.parametrize('bad_seed', [-1, True, False, '42', 1.5])
def test_session_config_seed_validation_rules(bad_seed):
    '''
    Given: A `SessionConfig` with missing or invalid `seed` values.
    When: Validating in `'train'` and `'evaluate'` modes.
    Then: Require non-negative int seed in `'train'`, allow `None` in
        `'evaluate'`, and reject invalid seed or deterministic types.
    '''
    missing = session_mod.SessionConfig()
    missing.orchestration.single_phase.num_epochs = 1
    with pytest.raises(base.ConfigValidationError, match='session.seed'):
        missing.validate(mode='train')

    invalid_train = session_mod.SessionConfig(seed=bad_seed)
    invalid_train.orchestration.single_phase.num_epochs = 1
    with pytest.raises(base.ConfigValidationError):
        invalid_train.validate(mode='train')

    bad_det = session_mod.SessionConfig(
        seed=0,
        deterministic='yes',  # type: ignore[arg-type]
    )
    bad_det.orchestration.single_phase.num_epochs = 1
    with pytest.raises(base.ConfigValidationError):
        bad_det.validate(mode='train')

    # evaluation allows seed=None, accepts valid int, rejects invalid
    eval_none = session_mod.SessionConfig(seed=None)
    eval_none.validate(mode='evaluate')
    eval_ok = session_mod.SessionConfig(seed=7)
    eval_ok.validate(mode='evaluate')
    eval_bad = session_mod.SessionConfig(seed=bad_seed)
    with pytest.raises(base.ConfigValidationError):
        eval_bad.validate(mode='evaluate')


def test_session_subsections_validation():
    '''
    Given: Sub-component configs (`DataLoaderConfig`, `EngineOptim`).
    When: Instantiating and validating with invalid parameters.
    Then: Raise ConfigValidationError for invalid patch sizes or epochs.
    '''
    # data loader validation for negative size
    with pytest.raises(base.ConfigValidationError):
        dataloader_sec.DataLoaderConfig(patch_size=-1).validate()

    # optim config missing T_max for CosAnneal
    with pytest.raises(
        base.ConfigValidationError,
        match='missing T_max for CosAnneal'
    ):
        engine_sec.EngineOptim(
            sched_cls='CosAnneal',
            sched_args={},
        ).validate()

    # tasks config invalid alpha fn
    with pytest.raises(
        base.ConfigValidationError,
        match='Invalid loss alpha function'
    ):
        engine_sec.EngineTask(alpha_fn='invalid_fn').validate()

    # phase start epoch larger than num epochs
    with pytest.raises(base.ConfigValidationError):
        orchestration_sec.PhaseConfig(
            start_epoch=10,
            num_epochs=5,
        ).validate()


# ----- `EvaluationConfig` tests
def test_evaluation_config_validation():
    '''
    Given: `EvaluationConfig` with various split configurations.
    When: `EvaluationConfig.validate()` is called.
    Then: Pass for valid splits and raise ConfigValidationError for
        invalid.
    '''
    # default split 'test' passes
    eval_sec.EvaluationConfig().validate()

    # 'val' split passes
    eval_sec.EvaluationConfig(split='val').validate()

    # invalid split raises
    with pytest.raises(base.ConfigValidationError):
        eval_sec.EvaluationConfig(split='invalid').validate()

    # valid_split property
    cfg = eval_sec.EvaluationConfig(split='val')
    assert cfg.valid_split == 'val'
    with pytest.raises(base.ConfigValidationError):
        _ = eval_sec.EvaluationConfig(split='invalid').valid_split
