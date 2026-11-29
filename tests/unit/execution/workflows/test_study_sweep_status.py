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
Unit tests verifying truthful terminal status propagation (AC-3).

Exercises `study.sweep.make_objective`, `study_sweep._build_runner`,
`ContinuousRunner`, `RunRecord`, `SessionLogger`, and a real local
`file://` `MLFlowTracker` across `COMPLETED`, `PRUNED`, `FAILED`, and
`INTERRUPTED` outcomes.
'''

# pylint: disable=protected-access,too-few-public-methods

# standard imports
import pathlib
import types
import typing
# third-party imports
import mlflow
import omegaconf
import optuna
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution.workflows.study_sweep as sweep_workflow
import landseg.session as session
import landseg.study.sweep.objectives as objectives_mod


# ----- terminal status propagation tests
@pytest.mark.parametrize(
    ('outcome', 'expected_mlflow_status'),
    [
        ('COMPLETED', 'FINISHED'),
        ('PRUNED', 'KILLED'),
        ('FAILED', 'FAILED'),
        ('INTERRUPTED', 'KILLED'),
    ],
)
def test_study_sweep_truthful_terminal_status_across_sinks(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    expected_mlflow_status: str,
):
    '''
    Given: A sweep trial wired to real `RunRecord`, `SessionLogger`,
        `step_results.json`, and local `file://` `MLFlowTracker`.
    When: Exiting via completion, Optuna prune, error, or interrupt.
    Then: Persist matching truthful status (`COMPLETED`, `PRUNED`,
        `FAILED`, or `INTERRUPTED`) in all four sinks.
    '''
    run_folder, mlflow_uri = _run_outcome_case(tmp_path, monkeypatch, outcome)
    run_paths = artifacts.resolve_session_run(
        tmp_path / 'exp',
        run_id=run_folder.name,
    )

    rec = session.RunRecord.from_run(run_paths)
    assert rec.status == outcome
    assert rec.tracker_run_id is not None
    assert rec.completed_at is not None

    report = artifacts.Controller[dict](run_paths.report).fetch()
    assert report is not None
    assert report['status'] == outcome

    step_results = artifacts.Controller[dict](run_paths.step_results).fetch()
    assert step_results is not None
    assert step_results['schema_id'] == 'step_results/v0.1.0'
    assert step_results['status'] == outcome

    mlflow.set_tracking_uri(mlflow_uri)
    ml_run = mlflow.get_run(rec.tracker_run_id)
    assert ml_run.info.status == expected_mlflow_status
    assert ml_run.data.tags.get('terminal_status') == outcome


# ----- private helpers
def _make_fake_epoch_engine(outcome: str):
    '''Create a minimal `EpochEngineLike` stub for deterministic runs.'''
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    class _FakeOpt:
        def __init__(self):
            self.optimizer = optimizer
            self.scheduler = None
            self.lrs = [0.01]

        def reconfigure(self, **_kwargs):
            '''No-op optimization reconfiguration for stub.'''

    class _FakeProgress:
        epoch = 0
        global_step = 0

    class _FakeTrainer:
        def __init__(self):
            self.model = model
            self.optimization = _FakeOpt()
            self.state = types.SimpleNamespace(progress=_FakeProgress())

    class _FakeEpochEngine:
        training_batch_count = 1

        def __init__(self):
            self.trainer = _FakeTrainer()
            self.evaluator = types.SimpleNamespace()

        def set_head_state(self, _active, _frozen):
            '''No-op head freeze state update for stub.'''

        def reset_head_state(self):
            '''No-op head state reset for stub.'''

        def run_epoch(self, epoch: int) -> core.SessionStepResults:
            '''Simulate one epoch or raise on epoch 2 for fault cases.'''
            self.trainer.state.progress.epoch = epoch
            self.trainer.state.progress.global_step = epoch
            if epoch == 2 and outcome == 'FAILED':
                raise RuntimeError('simulated training failure')
            if epoch == 2 and outcome == 'INTERRUPTED':
                raise KeyboardInterrupt()
            val = core.ValStepResults(
                head_metrics={
                    'landcover': core.AccumulatedMetrics(mean=0.5 + 0.1 * epoch)
                }
            )
            return core.SessionStepResults(
                training=core.TrainStepResults(total_objective=0.2),
                validation=val,
            )

    return _FakeEpochEngine()


def _make_trial(prune_on_epoch_2: bool):
    '''Build an Optuna-like trial stub optionally pruning at epoch 2.'''
    class _FakeTrial:
        def __init__(self):
            self.number = 0
            self.params: dict[str, object] = {}
            self.user_attrs: dict[str, object] = {}
            self.reports: list[tuple[float, int]] = []
            self._last_step = 0

        def suggest_float(self, name, low, high, **_kw):
            '''Record and return lower bound float.'''
            val = float(low if low <= high else high)
            self.params[name] = val
            return val

        def suggest_int(self, name, low, high, **_kw):
            '''Record and return lower bound int.'''
            _ = high
            val = int(low)
            self.params[name] = val
            return val

        def suggest_categorical(self, name, choices):
            '''Record and return first categorical choice.'''
            val = list(choices)[0]
            self.params[name] = val
            return val

        def report(self, value: float, step: int):
            '''Record reported intermediate value and step.'''
            self._last_step = step
            self.reports.append((value, step))

        def should_prune(self) -> bool:
            '''Trigger pruning at epoch 2 when configured.'''
            return prune_on_epoch_2 and self._last_step >= 2

        def set_user_attr(self, key: str, value: object):
            '''Store user attribute on stub trial.'''
            self.user_attrs[key] = value

    return _FakeTrial()


def _build_sweep_cfg(
    tmp_path: pathlib.Path,
    mlflow_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> configs.RootConfig:
    '''Create a compact continuous `RootConfig` wired to local MLflow.'''
    exp_root = tmp_path / 'exp'
    prep_root = tmp_path / 'prep'
    prep_paths = artifacts.PreparationPaths(root=prep_root)
    prep_paths.root.mkdir(parents=True, exist_ok=True)
    artifacts.Controller[dict](prep_paths.report).persist({'status': 'SUCCESS'})

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = str(exp_root)
    schema.execution.verbosity = 'silent'
    schema.data.preparation.output_dpath = str(prep_root)
    schema.session.device = 'cpu'
    schema.session.seed = 42
    schema.session.deterministic = False
    phase_0 = schema.session.orchestration.curriculum.single.phases[0]
    phase_0.num_epochs = 2
    phase_0.start_epoch = 1
    cfg = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )
    monkeypatch.setattr(cfg.session, 'trackers', ['mlflow'], raising=False)
    monkeypatch.setattr(cfg.session, 'tracking_uri', mlflow_uri, raising=False)
    return cfg


def _run_outcome_case(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> tuple[pathlib.Path, str]:
    '''Execute sweep case under target outcome and return folder + uri.'''
    monkeypatch.setenv('MLFLOW_ALLOW_FILE_STORE', 'true')
    mlruns_dir = tmp_path / 'mlruns'
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow_uri = mlruns_dir.as_uri()
    cfg = _build_sweep_cfg(tmp_path, mlflow_uri, monkeypatch)

    fake_specs = types.SimpleNamespace(
        summary=[],
        heads=types.SimpleNamespace(class_counts={'landcover': [1, 1]}),
        meta=types.SimpleNamespace(label_color_map=None),
        to_dict=lambda: {},
    )
    fake_engine = _make_fake_epoch_engine(outcome)

    monkeypatch.setattr(
        'landseg.execution.preflight.assert_target_ready',
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        'landseg.execution.pipelines.ModelTraining._build_context',
        lambda _self: fake_specs,
    )
    monkeypatch.setattr(
        'landseg.execution.pipelines.ModelTraining._build_model',
        lambda _self, _ds: fake_engine.trainer.model,
    )
    monkeypatch.setattr(
        'landseg.runtime.resolve_device',
        lambda _dev: 'cpu',
    )
    monkeypatch.setattr(
        'landseg.runtime.get_device_name',
        lambda _dev: 'CPU',
    )
    monkeypatch.setattr(
        'landseg.runtime.is_databricks',
        lambda: False,
    )
    monkeypatch.setattr(
        'landseg.runtime.collect_environment_info',
        lambda **_k: {'device': 'cpu'},
    )
    monkeypatch.setattr('landseg.runtime.get_git_commit', lambda: 'abc1234')
    monkeypatch.setattr('landseg.runtime.is_git_dirty', lambda: False)
    monkeypatch.setattr(
        'landseg.session.factory._get_engine_context',
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        'landseg.session.engine.build_engine',
        lambda *_a, **_k: fake_engine,
    )

    trial = _make_trial(prune_on_epoch_2=outcome == 'PRUNED')
    objective = objectives_mod.make_objective(
        sweep_workflow._build_runner,
        cfg,
    )

    try:
        if outcome == 'PRUNED':
            with pytest.raises(optuna.TrialPruned):
                objective(trial)  # type: ignore[arg-type]
        elif outcome == 'FAILED':
            with pytest.raises(RuntimeError, match='simulated'):
                objective(trial)  # type: ignore[arg-type]
        elif outcome == 'INTERRUPTED':
            with pytest.raises(KeyboardInterrupt):
                objective(trial)  # type: ignore[arg-type]
        else:
            score = objective(trial)  # type: ignore[arg-type]
            assert score == pytest.approx(0.7)
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()

    assert mlflow.active_run() is None
    run_folder = pathlib.Path(str(trial.user_attrs['run_folder']))
    return run_folder, mlflow_uri
