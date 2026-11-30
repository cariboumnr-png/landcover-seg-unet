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

'''Unit tests for study sweep workflow.'''

# pylint: disable=protected-access

# standard imports
import dataclasses
import pathlib
import typing
# third-party imports
import omegaconf
import optuna
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.workflows.study_sweep as sweep_pipeline
import landseg.study as study


# ----- `execute_study_sweep` workflow tests
def test_sweep_pipeline(tmp_path, monkeypatch):
    '''
    Given: A RootConfig instance and stubbed `study.run_sweep`.
    When: `execute_study_sweep` workflow executes.
    Then: Call `study.run_sweep` and return best result summary.
    '''
    @dataclasses.dataclass
    class MockStudyResult:
        '''Minimal study result stub for sweep workflow tests.'''
        best_value: float = 0.92
        best_params: dict = dataclasses.field(
            default_factory=lambda: {'lr': 0.01}
        )

    def mock_run_sweep(_builder, _config):
        return MockStudyResult()

    monkeypatch.setattr(sweep_pipeline.study, 'run_sweep', mock_run_sweep)

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = str(tmp_path)
    schema.session.seed = 42
    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )

    result = sweep_pipeline.execute_study_sweep(config)

    assert result == {'best_value': 0.92, 'best_params': {'lr': 0.01}}


def test_sweep_pipeline_persists_sweep_summary_envelope(tmp_path, monkeypatch):
    '''
    Given: `execute_study_sweep` returning a real `optuna.Study`.
    When: Workflow completes.
    Then: Persist `SweepSummary` (`sweep_summary/v0.1.0`) under
        `ArtifactPaths.sweeps` and return summary metadata (AC-1).
    '''
    opt_study = optuna.create_study(
        study_name='wf_sweep',
        direction='maximize',
    )
    opt_study.optimize(
        lambda t: t.suggest_float('optimizer.lr', 0.1, 0.9),
        n_trials=2,
    )
    monkeypatch.setattr(
        sweep_pipeline.study,
        'run_sweep',
        lambda _b, _c: opt_study,
    )

    cfg = configs.RootConfig(command='study-sweep')
    cfg.execution.exp_root = str(tmp_path / 'exp')
    cfg.session.seed = 42
    cfg.study.sweep.study_name = 'wf_sweep'

    result = sweep_pipeline.execute_study_sweep(cfg)
    assert result['study_name'] == 'wf_sweep'
    assert result['best_value'] == pytest.approx(opt_study.best_value)
    summary_fp = pathlib.Path(result['sweep_summary_fpath'])
    assert summary_fp.is_file()
    loaded = study.load_sweep_summary(
        artifacts.ArtifactPaths.from_config(cfg).sweeps,
        'wf_sweep',
    )
    assert loaded.schema_id == 'sweep_summary/v0.1.0'
    assert loaded.trial_counts['completed'] == 2


def test_runner_builder(tmp_path):
    '''
    Given: A RootConfig instance.
    When: `_build_runner` is called.
    Then: Return step results path and callable wrapper.
    '''
    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = str(tmp_path)
    schema.session.seed = 42
    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )

    step_results, wrapper = sweep_pipeline._build_runner(config)

    assert isinstance(step_results, pathlib.Path)
    assert callable(wrapper)
