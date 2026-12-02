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

'''Boundary unit tests for `landseg.execution` workflow orchestrations.'''

# standard imports
import dataclasses
import json
import pathlib
import types
import typing
# third-party imports
import mlflow
import optuna
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution as execution
import landseg.geopipe as geopipe
import landseg.models as models
import landseg.runtime as runtime
import landseg.session as session
import landseg.study as study
import tests.fixtures.configs as fixture_configs
import tests.fixtures.models as fixture_models


# ----- workflow orchestration contracts (`diagnose-overfit`, `study-*`)
def test_diagnose_overfit_workflow_contracts(
    tmp_path,
    monkeypatch,
    micro_dataspecs,
):
    '''
    Given: A `RootConfig` targeting `diagnose-overfit` and scripted
        runner outcomes.
    When: Reaching target IoU, exhausting max epochs, or hitting dataspec
        error.
    Then: Persist `SUCCESS` or `FAILED` summary and propagate error.
    '''
    cfg = fixture_configs.make_root_config(
        tmp_path,
        command='diagnose-overfit',
    )
    monkeypatch.setattr(
        geopipe,
        'build_overfit_dataspec',
        lambda **_k: micro_dataspecs,
    )
    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: fixture_models.make_fake_multihead_model(),
    )
    monkeypatch.setattr(runtime, 'resolve_device', lambda _dev: 'cpu')
    monkeypatch.setattr('landseg._constants.OVERFIT_MAX_EPOCH', 3)

    @dataclasses.dataclass
    class _EpochRes:
        loss: float
        target_metrics: float
        training: types.SimpleNamespace = dataclasses.field(init=False)
        validation: types.SimpleNamespace = dataclasses.field(
            default_factory=types.SimpleNamespace,
        )

        def __post_init__(self):
            self.training = types.SimpleNamespace(total_objective=self.loss)

        def track(self, _metric_name: str, _heads: object) -> None:
            '''No-op metric tracker for stub.'''

    script = [_EpochRes(0.4, 0.72), _EpochRes(0.01, 0.995)]
    calls: dict[str, typing.Any] = {'epochs': 0, 'active_heads': None}

    def _run_ep(ep: int) -> _EpochRes:
        calls['epochs'] += 1
        return script[min(ep - 1, len(script) - 1)]

    monkeypatch.setattr(
        session,
        'build_session_runner',
        lambda **_k: types.SimpleNamespace(
            set_head_state=lambda *, active_heads: calls.update(
                {'active_heads': active_heads},
            ),
            run_epoch=_run_ep,
        ),
    )

    execution.execute_command(cfg)
    assert calls['epochs'] == 2
    summary_fp = (
        tmp_path / 'results' / 'overfit_test' / 'log' / 'overfit_summary.json'
    )
    summary = json.loads(summary_fp.read_text(encoding='utf-8'))
    assert summary['status'] == 'SUCCESS'
    assert summary['results']['overfit_reached'] is True

    calls['epochs'] = 0
    script[:] = [_EpochRes(0.3, 0.55)]
    execution.execute_command(cfg)
    miss = json.loads(summary_fp.read_text(encoding='utf-8'))
    assert miss['status'] == 'FAILED'
    assert miss['results']['final_epoch'] == 3

    def _boom(**_kw):
        raise ValueError('No valid block for testing is found')

    monkeypatch.setattr(geopipe, 'build_overfit_dataspec', _boom)
    with pytest.raises(ValueError, match='No valid block'):
        execution.execute_command(cfg)


def test_study_analysis_workflow_persists_sweep_summary(tmp_path):
    '''
    Given: A `minimize` Optuna study persisted in SQLite storage.
    When: Executing `'study-analysis'` via `execution.execute_command`.
    Then: Rank lowest value first, write `SweepSummary`, and omit legacy
        dir.
    '''
    exp_root = tmp_path / 'exp'
    db_fp = tmp_path / 'analysis_test.db'
    storage_uri = f'sqlite:///{db_fp.as_posix()}'

    opt_study = optuna.create_study(
        study_name='min_analysis',
        storage=storage_uri,
        direction='minimize',
    )
    opt_study.optimize(lambda t: [0.55, 0.14, 0.32][t.number], n_trials=3)

    cfg = fixture_configs.make_root_config(exp_root, command='study-analysis')
    cfg.study.sweep.study_name = 'min_analysis'
    cfg.study.sweep.storage = storage_uri
    cfg.study.sweep.direction = 'minimize'

    result = execution.execute_command(cfg)
    assert result['schema_id'] == 'sweep_summary/v0.1.0'
    assert result['direction'] == 'minimize'
    assert result['best_trial']['value'] == pytest.approx(0.14)
    assert [r['value'] for r in result['ranked_trials']] == [0.14, 0.32, 0.55]
    assert not (exp_root / 'analysis').exists()

    loaded = study.load_sweep_summary(
        artifacts.ArtifactPaths.from_exp_root(exp_root).sweeps,
        'min_analysis',
    )
    assert loaded.as_dict == result


def test_study_baseline_workflow_repro_multi_seed_and_promotion(
    tmp_path,
    monkeypatch,
    micro_dataspecs,
    runtime_env_stubber,
    dummy_checkpoint_recorder,
):
    '''
    Given: Clean/dirty git state, multi-seed config, and persisted sweep.
    When: Running `'study-baseline'` via `execution.execute_command`.
    Then: Enforce clean tree, resume seeds, register entry, and promote.
    '''
    exp_root = tmp_path / 'exp_base'
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    artifacts.Controller[dict](art.data_preparation.report).persist({
        'status': 'SUCCESS',
    })

    git_state, fail_seed = _install_baseline_stubs(
        monkeypatch,
        micro_dataspecs,
        runtime_env_stubber,
        dummy_checkpoint_recorder,
    )
    cfg = fixture_configs.make_root_config(exp_root, command='study-baseline')
    cfg.study.baseline.name = 'base_v1'
    cfg.study.baseline.seeds = [42, 43]
    cfg.study.baseline.allow_dirty = False
    cfg.session.orchestration.curriculum.single.phases[0].num_epochs = 2

    with pytest.raises(RuntimeError, match='dirty'):
        execution.execute_command(cfg)

    git_state['dirty'] = False
    fail_seed['target'] = 43
    with pytest.raises(RuntimeError, match='oom during seed'):
        execution.execute_command(cfg)

    fail_seed['target'] = None
    entry_dict = execution.execute_command(cfg)
    assert entry_dict['baseline_name'] == 'base_v1'
    assert len(entry_dict['runs']) == 2
    assert entry_dict['representative_run']['seed'] in {42, 43}
    _assert_sweep_promotion(exp_root, art, cfg)


def _assert_sweep_promotion(
    exp_root: pathlib.Path,
    art: artifacts.ArtifactPaths,
    cfg: configs.RootConfig,
) -> None:
    '''Run a 1-trial sweep, persist summary, and promote to baseline.'''
    cfg.study.sweep.preset_name = 'quick'
    opt_study = optuna.create_study(
        study_name='promo_sweep',
        direction='maximize',
    )

    def _trial_fn(trial: optuna.Trial) -> float:
        trial.suggest_float('optimizer.weight_decay', 1e-5, 1e-2, log=True)
        trial.suggest_int('data.batch_size', 16, 48, step=16)
        trial.suggest_categorical('runtime.use_amp', [False, True])
        return trial.suggest_float('optimizer.lr', 0.001, 0.01)

    opt_study.optimize(_trial_fn, n_trials=1)
    summary = study.build_sweep_summary(
        opt_study,
        cfg,
        sweeps_root=art.sweeps.root,
    )
    study.persist_sweep_artifacts(summary, opt_study, art.sweeps)

    promo = fixture_configs.make_root_config(exp_root, command='study-baseline')
    promo.study.baseline.name = 'promoted_v1'
    promo.study.baseline.seeds = [42]
    promo.study.baseline.comparison_class = 'tuning_experiment'
    promo.study.baseline.source_sweep_study = 'promo_sweep'
    promo.study.baseline.source_trial_number = 0
    promo.study.sweep.storage = 'sqlite:///nonexistent_ephemeral.db'
    promo.session.orchestration.curriculum.single.phases[0].num_epochs = 2

    promoted = execution.execute_command(promo)
    assert promoted['baseline_name'] == 'promoted_v1'
    assert promoted['source_sweep']['trial_number'] == 0


def test_study_sweep_workflow_persists_summary(tmp_path, monkeypatch):
    '''
    Given: `study.run_sweep` returning a real `optuna.Study`.
    When: Executing `'study-sweep'` via `execution.execute_command`.
    Then: Persist `SweepSummary` under `ArtifactPaths.sweeps`.
    '''
    opt_study = optuna.create_study(study_name='wf_sweep', direction='maximize')
    opt_study.optimize(
        lambda t: t.suggest_float('optimizer.lr', 0.1, 0.9),
        n_trials=2,
    )
    monkeypatch.setattr(study, 'run_sweep', lambda _b, _c: opt_study)

    cfg = fixture_configs.make_root_config(
        tmp_path / 'exp',
        command='study-sweep',
    )
    cfg.session.seed = 42
    cfg.study.sweep.study_name = 'wf_sweep'

    result = execution.execute_command(cfg)
    assert result['study_name'] == 'wf_sweep'
    assert result['best_value'] == pytest.approx(opt_study.best_value)
    assert pathlib.Path(result['sweep_summary_fpath']).is_file()
    sweeps = artifacts.ArtifactPaths.from_config(cfg).sweeps
    loaded = study.load_sweep_summary(sweeps, 'wf_sweep')
    assert loaded.schema_id == 'sweep_summary/v0.1.0'
    assert loaded.trial_counts['completed'] == 2


@pytest.mark.parametrize(
    'status_spec',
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
    micro_disk_dataspecs,
    runtime_env_stubber,
    status_spec: tuple[str, str],
):
    '''
    Given: `study-sweep` running real `ContinuousRunner` wired to local
        `file://` `MLFlowTracker` with real `.npz` dataspecs and stub
        model.
    When: Exiting via completion, Optuna prune, error, or interrupt.
    Then: Persist matching status across `RunRecord`, `report.json`,
        `step_results.json`, and `MLFlowTracker`.
    '''
    outcome, expected_mlflow_status = status_spec
    exp_root = tmp_path / 'exp'
    cfg, mlflow_uri = _setup_sweep_status_case(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        micro_disk_dataspecs=micro_disk_dataspecs,
        runtime_env_stubber=runtime_env_stubber,
        outcome=outcome,
    )
    try:
        if outcome == 'FAILED':
            with pytest.raises(RuntimeError, match='simulated'):
                execution.execute_command(cfg)
        elif outcome == 'INTERRUPTED':
            with pytest.raises(KeyboardInterrupt):
                execution.execute_command(cfg)
        else:
            execution.execute_command(cfg)
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()

    run_paths = artifacts.resolve_session_run(exp_root, run_id='run_0001')
    rec = session.RunRecord.from_run(run_paths)
    assert rec.status == outcome
    assert rec.tracker_run_id is not None and rec.completed_at is not None

    report = artifacts.Controller[dict](run_paths.report).fetch()
    assert report and report['status'] == outcome
    step_results = artifacts.Controller[dict](run_paths.step_results).fetch()
    assert step_results and step_results['status'] == outcome

    mlflow.set_tracking_uri(mlflow_uri)
    ml_run = mlflow.get_run(rec.tracker_run_id)
    assert ml_run.info.status == expected_mlflow_status
    assert ml_run.data.tags.get('terminal_status') == outcome


# ----- private helpers
def _install_baseline_stubs(
    monkeypatch: pytest.MonkeyPatch,
    micro_dataspecs: core.DataSpecs,
    runtime_env_stubber: typing.Any,
    dummy_checkpoint_recorder: typing.Any,
) -> tuple[dict[str, bool], dict[str, int | None]]:
    '''Install boundary stubs for multi-seed `study-baseline` tests.'''
    git_state = {'dirty': True}
    fail_seed: dict[str, int | None] = {'target': None}

    monkeypatch.setattr(
        geopipe,
        'build_dataspec',
        lambda *_a, **_k: micro_dataspecs,
    )
    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: fixture_models.make_fake_multihead_model(),
    )
    monkeypatch.setattr(runtime, 'seed_everything', lambda *_a, **_k: None)
    runtime_env_stubber(git_state)

    def _build_seed_runner(*, context, session_type='continuous', **_kw):
        if session_type == 'evaluate':
            eval_model = fixture_models.make_fake_multihead_model()

            def _eval_epoch(_ep: int) -> core.SessionStepResults:
                return core.SessionStepResults(
                    validation=core.ValStepResults(
                        head_metrics={
                            'head_1': core.AccumulatedMetrics(
                                cmatrix=[[8, 2], [1, 9]],
                                mean=0.72,
                            ),
                        },
                        mtl_metrics={},
                    ),
                )

            return types.SimpleNamespace(
                evaluator=types.SimpleNamespace(
                    model=eval_model,
                    device='cpu',
                ),
                set_head_state=lambda **_k: None,
                run_epoch=_eval_epoch,
            )

        seed_val = context.seed
        sp = context.session_paths

        def _execute():
            if seed_val == fail_seed['target']:
                raise RuntimeError('oom during seed')
            val = 0.70 + 0.05 * (seed_val % 3)
            best_ck = dummy_checkpoint_recorder(sp, val)
            rec = session.RunRecord.start(
                run=sp,
                identity=context.run_record_identity,
                selection_metric_name='iou',
            )
            rec.finalize(
                status='COMPLETED',
                final_checkpoint=best_ck,
                selection_metric_value=val,
            )
            artifacts.Controller[dict](sp.report).persist({
                'status': 'COMPLETED',
                'results': {'best_value': val},
            })
            return val

        return types.SimpleNamespace(execute=_execute)

    monkeypatch.setattr(session, 'build_session_runner', _build_seed_runner)
    return git_state, fail_seed


def _setup_sweep_status_case(
    *,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    micro_disk_dataspecs: core.DataSpecs,
    runtime_env_stubber: typing.Callable[[], None],
    outcome: str,
) -> tuple[configs.RootConfig, str]:
    '''Configure `study-sweep` terminal status test case and stubs.'''
    exp_root = tmp_path / 'exp'
    monkeypatch.setenv('MLFLOW_ALLOW_FILE_STORE', 'true')
    mlruns_dir = tmp_path / 'mlruns'
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow_uri = mlruns_dir.as_uri()

    cfg = fixture_configs.make_root_config(exp_root, command='study-sweep')
    art = artifacts.ArtifactPaths.from_config(cfg)
    artifacts.Controller[dict](art.data_preparation.report).persist(
        {'status': 'SUCCESS'},
    )
    cfg.session.device, cfg.session.seed = 'cpu', 42
    cfg.session.deterministic = False
    cfg.session.dataloader.patch_size = 32
    cfg.session.dataloader.batch_size = 1
    phase_0 = cfg.session.orchestration.curriculum.single.phases[0]
    phase_0.num_epochs, phase_0.start_epoch = 2, 1
    phase_0.active_heads = ['head_1']
    cfg.study.sweep.study_name = f'status_{outcome.lower()}'
    cfg.study.sweep.preset_name, cfg.study.sweep.n_trials = 'quick', 1
    cfg.study.sweep.storage = None  # type: ignore[assignment]
    cfg.study.sweep.selection_metric = 'iou'
    cfg.session.trackers = ['mlflow']
    cfg.session.tracking_uri = mlflow_uri

    base_model = fixture_models.make_fake_multihead_model()
    saw_eval = {'flag': False}
    orig_forward = base_model.forward

    def _scripted_forward(x, ids_domain=None, vec_domain=None):
        if not base_model.training:
            saw_eval['flag'] = True
        elif saw_eval['flag']:
            if outcome == 'FAILED':
                raise RuntimeError('simulated training failure')
            if outcome == 'INTERRUPTED':
                raise KeyboardInterrupt()
        return orig_forward(x, ids_domain, vec_domain)

    base_model.forward = _scripted_forward  # type: ignore[method-assign]
    monkeypatch.setattr(
        geopipe,
        'build_dataspec',
        lambda *_a, **_k: micro_disk_dataspecs,
    )
    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: base_model,
    )
    runtime_env_stubber()
    if outcome == 'PRUNED':
        monkeypatch.setattr(optuna.Trial, 'should_prune', lambda _self: True)

    return cfg, mlflow_uri
