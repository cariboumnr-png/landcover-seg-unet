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

'''Boundary unit tests for `landseg.session` orchestration & instrumentation.'''

# standard imports
import dataclasses
import json
import pathlib
import shutil
import typing
import unittest.mock
# third-party imports
import numpy
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.session as session
import landseg.session.data as session_data
import landseg.session.engine as engine_pkg
import landseg.session.instrumentation as inst_pkg
import landseg.session.orchestration as orch_pkg
import landseg.session.orchestration.runner as runner_pkg


# ----- instrumentation dispatcher & builder tests
def test_callback_dispatcher_and_build_dispatcher():
    '''
    Given: Custom observer stub and `build_dispatcher`.
    When: Registering, broadcasting lifecycle events, and deregistering.
    Then: Avoid duplicates, forward events, expose run ID, validate args.
    '''
    observer = typing.cast(typing.Any, _ObserverStub())
    dispatcher = inst_pkg.CallbackDispatcher()
    dispatcher.register(observer)
    dispatcher.register(observer)
    assert len(dispatcher.callbacks) == 1
    assert dispatcher.tracker_run_id == 'mlflow-run-42'

    dispatcher.on_session_step_begin()
    dispatcher.on_epoch_begin(1)
    dispatcher.on_train_policy_begin()
    dispatcher.on_val_policy_begin()
    dispatcher.on_infer_policy_begin()
    dispatcher.on_batch_begin('Training', 1)
    dispatcher.on_val_batch_end()
    dispatcher.on_infer_batch_end()
    dispatcher.on_epoch_end(1)
    dispatcher.on_train_policy_end(core.TrainStepResults())
    dispatcher.on_val_policy_end(core.ValStepResults())
    dispatcher.on_session_end(status='PRUNED')
    assert ('on_session_end', 'PRUNED') in observer.calls
    assert 'on_batch_begin' in observer.calls

    dispatcher.deregister(observer)
    assert observer not in dispatcher.callbacks

    default_disp = inst_pkg.build_dispatcher()
    assert isinstance(default_disp, inst_pkg.CallbackDispatcher)
    assert len(default_disp.callbacks) == 4

    with pytest.raises(AssertionError, match='URI not provided'):
        inst_pkg.build_dispatcher(trackers=['tb'], uri=None)


# ----- checkpoint catalog tests
def test_checkpoint_catalog_round_trip_and_relocation(tmp_path):
    '''
    Given: Single-phase best and last checkpoints saved via catalog.
    When: Persisting, reloading, and relocating the run folder.
    Then: Store relative paths and resolve `final` after relocation.
    '''
    run = artifacts.SessionPaths.allocate_run(tmp_path / 'r1')
    run.init_pipeline_folders()
    best_pt = run.best_checkpoint('base_epoch')
    last_pt = run.last_checkpoint('base_epoch')
    best_pt.write_bytes(b'best')
    last_pt.write_bytes(b'last')

    cat = orch_pkg.CheckpointCatalog(run=run)
    cat.record_save(
        'base',
        last_fpath=last_pt,
        epoch=1,
        best_fpath=best_pt,
        metric=0.72,
    )
    cat.record_save(
        'base',
        last_fpath=last_pt,
        epoch=2,
        best_fpath=None,
        metric=0.68,
    )
    cat.mark_phase_completed('base')
    cat.persist()

    raw = json.loads(run.checkpoint_catalog.read_text(encoding='utf-8'))
    assert raw['policy'] == 'last_phase_best'
    assert raw['phases']['base']['best_fpath'] == 'checkpoints/base_epoch_best.pt'

    moved_dir = tmp_path / 'moved_run'
    shutil.move(str(run.effective_run_folder), str(moved_dir))
    moved_run = artifacts.SessionPaths.from_run_folder(moved_dir)
    moved_cat = orch_pkg.CheckpointCatalog.from_run(moved_run)
    assert moved_cat.final == moved_dir / 'checkpoints' / 'base_epoch_best.pt'


def test_checkpoint_catalog_multi_phase_and_errors(tmp_path):
    '''
    Given: Multi-phase checkpoint catalog, deleted file, and empty run.
    When: Querying `final`, `final_metric`, or missing run catalogs.
    Then: Pick last phase best and raise `ArtifactError` on gaps.
    '''
    run2 = artifacts.SessionPaths.allocate_run(tmp_path / 'r2')
    run2.init_pipeline_folders()
    p1_b = run2.best_checkpoint('p1_epoch')
    p1_l = run2.last_checkpoint('p1_epoch')
    p2_b = run2.best_checkpoint('p2_epoch')
    p2_l = run2.last_checkpoint('p2_epoch')
    for fp in (p1_b, p1_l, p2_b, p2_l):
        fp.write_bytes(b'pt')

    cat = orch_pkg.CheckpointCatalog(run=run2)
    cat.record_save('p1', last_fpath=p1_l, epoch=1, best_fpath=p1_b, metric=0.9)
    cat.record_save('p2', last_fpath=p2_l, epoch=1, best_fpath=p2_b, metric=0.6)
    cat.persist()
    loaded = orch_pkg.CheckpointCatalog.from_run(run2)
    assert loaded.final == p2_b
    assert loaded.final_metric == pytest.approx(0.6)

    p2_b.unlink()
    with pytest.raises(artifacts.ArtifactError, match='does not exist'):
        _ = loaded.final

    empty_run = artifacts.SessionPaths.allocate_run(tmp_path / 'empty')
    empty_run.init_pipeline_folders()
    with pytest.raises(artifacts.ArtifactError, match='No checkpoint catalog'):
        orch_pkg.CheckpointCatalog.from_run(empty_run)


# ----- run record provenance tests
def test_run_record_identity_and_completion(tmp_path):
    '''
    Given: Initialized `SessionPaths` and configs differing only in seed.
    When: Starting and completing `RunRecord`.
    Then: Keep seedless fingerprints identical and reload saved metadata.
    '''
    prep = artifacts.PreparationPaths(root=tmp_path / 'prepared')
    prep.root.mkdir(parents=True)
    prep.splits_prepared_blocks.write_text('{"train": ["b0"]}', 'utf-8')
    prep.schema.write_text('{"heads": {"lc": 2}}', 'utf-8')
    run = artifacts.SessionPaths.allocate_run(tmp_path / 'res')
    run.init_pipeline_folders()

    kw = {
        'deterministic': True,
        'preparation_paths': prep,
        'environment': {'device': 'cpu', 'use_amp': False},
        'framework': {
            'landseg_version': 'v0.6.0',
            'git_commit': 'abc',
            'git_dirty': False,
        },
        'started_at': '2026-01-01T00:00:00',
    }
    id_a = orch_pkg.RunRecord.build_identity(
        config_dict={'session': {'seed': 42}, 'models': {'ch': 8}},
        seed=42,
        **kw,
    )
    id_b = orch_pkg.RunRecord.build_identity(
        config_dict={'session': {'seed': 99}, 'models': {'ch': 8}},
        seed=99,
        **kw,
    )
    assert id_a['config_fingerprint'] != id_b['config_fingerprint']
    assert id_a['config_fingerprint_no_seed'] == id_b['config_fingerprint_no_seed']

    rec = orch_pkg.RunRecord.start(
        run=run,
        identity=id_a,
        selection_metric_name='miou',
    )
    assert 'prepared_splits_sha256' in rec.data_identity
    ckpt = run.best_checkpoint('single_epoch')
    ckpt.write_bytes(b'pt')

    finalized = rec.finalize(
        status='COMPLETED',
        final_checkpoint=ckpt,
        selection_metric_value=0.875,
        tracker_run_id='mlflow-99',
        completed_at='2026-01-01T00:05:00',
    )
    assert finalized['status'] == 'COMPLETED'
    loaded = orch_pkg.RunRecord.from_run(run)
    assert loaded.final_checkpoint == ckpt
    assert loaded.selection_metric_value == pytest.approx(0.875)


def test_run_record_validation_and_corrupt_payload(tmp_path):
    '''
    Given: Started `RunRecord` and invalid terminal status or schema ID.
    When: Finalizing with `-inf` / bad status or reloading corrupt JSON.
    Then: Sanitize `-inf` to None and raise expected validation errors.
    '''
    run = artifacts.SessionPaths.allocate_run(tmp_path / 'res_bad')
    run.init_pipeline_folders()
    identity = orch_pkg.RunRecord.build_identity(
        config_dict={'session': {'seed': 1}},
        seed=1,
        deterministic=False,
        environment={'device': 'cpu'},
        framework={
            'landseg_version': 'v0.6.0',
            'git_commit': 'abc',
            'git_dirty': False,
        },
        started_at='2026-01-01T00:00:00',
    )
    rec = orch_pkg.RunRecord.start(
        run=run,
        identity=identity,
        selection_metric_name='miou',
    )
    with pytest.raises(ValueError, match='Invalid terminal status'):
        rec.finalize(status='SUCCESS')  # type: ignore[arg-type]

    failed = rec.finalize(status='FAILED', selection_metric_value=float('-inf'))
    assert failed['selection_metric_value'] is None

    bad = dict(failed)
    bad['schema_id'] = 'wrong/v0'
    run.run_record.write_text(json.dumps(bad), encoding='utf-8')
    with pytest.raises(artifacts.ArtifactError):
        orch_pkg.RunRecord.from_run(run)


# ----- orchestration runner tests
def test_continuous_runner_run_and_execute(
    mock_trainer,
    mock_evaluator,
    mock_session_paths,
    session_config,
    mocker,
):
    '''
    Given: `ContinuousRunner` with 2-epoch phase and varying epoch metrics.
    When: Running generator `run()` and executing `execute()`.
    Then: Persist checkpoints/catalog and return best catalog metric (`0.85`).
    '''
    epoch_runner = engine_pkg.EpochRunner(
        mode='train_eval',
        trainer=mock_trainer,
        evaluator=mock_evaluator,
    )
    mock_session_paths.init_pipeline_folders()
    base_cfg = _make_base_runner_cfg(mock_session_paths)
    mocker.patch(
        'landseg.artifacts.save_checkpoint',
        side_effect=lambda **kw: pathlib.Path(kw['fpath']).write_bytes(b'pt'),
    )
    on_end = mocker.spy(mock_trainer.dispatcher, 'on_session_end')

    phase = dataclasses.replace(
        session_config.orchestration.single_phase,
        num_epochs=2,
    )
    runner = orch_pkg.ContinuousRunner(
        phase=phase,
        epoch_runner=epoch_runner,
        base_config=base_cfg,
        dispatcher=mock_trainer.dispatcher,
    )
    steps = list(runner.run())
    assert len(steps) == 2 and steps[-1].is_run_end is True
    assert runner.terminal_status == 'COMPLETED'
    assert on_end.call_args.kwargs.get('status') == 'COMPLETED'

    scores = {1: 0.85, 2: 0.62}

    def fake_epoch(epoch: int) -> core.SessionStepResults:
        assert epoch_runner.trainer is not None
        epoch_runner.trainer.state.progress.epoch = epoch
        epoch_runner.trainer.state.progress.global_step = epoch
        return core.SessionStepResults(
            training=core.TrainStepResults(total_objective=0.1),
            validation=core.ValStepResults(
                head_metrics={'landcover': core.AccumulatedMetrics(mean=scores[epoch])}
            ),
        )

    mocker.patch.object(epoch_runner, 'run_epoch', side_effect=fake_epoch)
    best_metric = orch_pkg.ContinuousRunner(
        phase=phase,
        epoch_runner=epoch_runner,
        base_config=base_cfg,
        dispatcher=mock_trainer.dispatcher,
    ).execute()
    assert best_metric == pytest.approx(0.85)
    recorded_rec = orch_pkg.RunRecord.from_run(mock_session_paths)
    assert recorded_rec.selection_metric_value == pytest.approx(0.85)


def test_curriculum_runner_sequence(
    mock_trainer,
    mock_evaluator,
    mock_session_paths,
    session_config,
    mocker,
):
    '''
    Given: `CurriculumRunner` configured with two sequential 1-epoch phases.
    When: Iterating `run()`.
    Then: Execute both phases in order and mark both complete in catalog.
    '''
    epoch_runner = engine_pkg.EpochRunner(
        mode='train_eval',
        trainer=mock_trainer,
        evaluator=mock_evaluator,
    )
    mock_session_paths.init_pipeline_folders()
    mocker.patch('landseg.artifacts.save_checkpoint', autospec=True)
    phase = session_config.orchestration.single_phase
    p1 = dataclasses.replace(phase, name='phase_1', num_epochs=1)
    p2 = dataclasses.replace(phase, name='phase_2', num_epochs=1)

    curr = orch_pkg.CurriculumRunner(
        training_phases=[p1, p2],
        epoch_runner=epoch_runner,
        base_config=_make_base_runner_cfg(mock_session_paths),
        dispatcher=mock_trainer.dispatcher,
    )
    steps = list(curr.run())
    assert [s.phase_name for s in steps] == ['phase_1', 'phase_2']
    raw_cat = artifacts.Controller[dict](
        mock_session_paths.checkpoint_catalog
    ).fetch()
    assert raw_cat['phases']['phase_1']['completed'] is True
    assert raw_cat['phases']['phase_2']['completed'] is True


# ----- preview inference & block selection tests
def test_select_representative_block_and_missing_ckpt(
    tmp_path,
    dataspecs,
    mock_model,
    session_config,
):
    '''
    Given: Multi-block label archives and missing checkpoint path.
    When: Calling `select_representative_block` and `run_preview_inference`.
    Then: Pick the most diverse block, reject empty sets, skip missing `.pt`.
    '''
    b0 = tmp_path / 'row_0000_col_0000.npz'
    lbl0 = numpy.zeros((2, 64, 64), dtype=numpy.uint8)
    lbl0[0, 10:30, 10:30] = 1
    lbl0[0, 30:50, 30:50] = 2
    numpy.savez(b0, label=lbl0)
    b1 = tmp_path / 'row_0000_col_0064.npz'
    numpy.savez(b1, label=numpy.zeros((2, 64, 64), dtype=numpy.uint8))

    name, path = session.select_representative_block(
        {'row_0000_col_0000': b0, 'row_0000_col_0064': b1},
        label_key='label',
    )
    assert (name, path) == ('row_0000_col_0000', b0)

    with pytest.raises(ValueError, match='No test blocks'):
        session.select_representative_block({})

    missing_res = session.run_preview_inference(
        checkpoint_fpath=tmp_path / 'missing.pt',
        dataspecs=dataspecs,
        model=mock_model,
        config=session_config,
        device='cpu',
    )
    assert missing_res is None


def test_run_preview_inference_mosaic_and_gating(
    tmp_path,
    dataspecs,
    mock_model,
    session_config,
):
    '''
    Given: Contiguous split and non-contiguous split with parent gating.
    When: Running `session.run_preview_inference`.
    Then: Stitch contiguous grid outputs and zero gated child predictions.
    '''
    ckpt_path = tmp_path / 'best.pt'
    torch.save(
        {'model': mock_model.state_dict(), 'metric': 0.5, 'epoch': 1, 'step': 1},
        ckpt_path,
    )
    res = session.run_preview_inference(
        checkpoint_fpath=ckpt_path,
        dataspecs=dataspecs,
        model=mock_model,
        config=session_config,
        device='cpu',
    )
    assert isinstance(res, core.InferStepResults)
    assert res.infer_inputs is not None
    assert res.infer_preds is not None
    assert res.infer_inputs.shape == (4, 256, 256)
    assert res.infer_preds['head_1'].shape == (256, 256)

    blk_g = tmp_path / 'blk_g.npz'
    numpy.savez(
        blk_g,
        image=numpy.zeros((4, 256, 256), dtype=numpy.float32),
        label=numpy.ones((2, 256, 256), dtype=numpy.uint8),
    )
    gated_specs = dataclasses.replace(
        dataspecs,
        meta=dataclasses.replace(dataspecs.meta, test_blks_grid=(0, 0)),
        heads=dataclasses.replace(
            dataspecs.heads,
            head_parent={'head_1': None, 'head_2': 'head_1'},
            head_parent_cls={'head_1': None, 'head_2': 2},
        ),
        splits=dataclasses.replace(dataspecs.splits, test={'blk_g': blk_g}),
        domains=dataclasses.replace(
            dataspecs.domains,
            test={'ids_domain': None, 'vec_domain': None},
        ),
    )
    fixed_model = _FixedHeadPredictionModel()
    gated_ckpt = tmp_path / 'gated.pt'
    torch.save(
        {'model': fixed_model.state_dict(), 'metric': 0.5, 'epoch': 1, 'step': 1},
        gated_ckpt,
    )
    gated_res = session.run_preview_inference(
        checkpoint_fpath=gated_ckpt,
        dataspecs=gated_specs,
        model=fixed_model,
        config=session_config,
        device='cpu',
    )
    assert gated_res is not None
    assert gated_res.infer_preds is not None
    assert torch.all(gated_res.infer_preds['head_1'] == 1)
    assert torch.all(gated_res.infer_preds['head_2'] == 0)


# ----- top-level session builder tests
@pytest.mark.parametrize(
    'spec',
    [
        ('overfit', session.EpochRunner, 'train_eval'),
        ('evaluate', session.EpochRunner, 'eval_only'),
        ('continuous', session.ContinuousRunner, None),
        ('curriculum', session.CurriculumRunner, None),
    ],
)
def test_build_session_runner_variants(
    session_config,
    dataspecs,
    mock_model,
    mock_session_paths,
    spec,
):
    '''
    Given: Valid `DataSpecs`, model, config, and session paths.
    When: Calling `session.build_session_runner` for each session type.
    Then: Return expected runner or `EpochRunner` mode.
    '''
    session_type, expected_cls, expected_mode = spec
    if session_type == 'curriculum':
        session_config.orchestration.curriculum.schema = 'baseline'
    ctx = session.SessionBuildContext(
        device='cpu',
        session_paths=mock_session_paths,
        eval_dataset='val',
    )
    runner = session.build_session_runner(
        dataspecs=dataspecs,
        model=mock_model,
        config=session_config,
        context=ctx,
        session_type=session_type,
    )
    assert isinstance(runner, expected_cls)
    if expected_mode is not None:
        assert isinstance(runner, session.EpochRunner)
        assert runner.mode == expected_mode


def test_build_session_runner_databricks_and_seed_forwarding(
    session_config,
    dataspecs,
    mock_model,
    mock_session_paths,
    mocker,
):
    '''
    Given: `SessionBuildContext` with `is_databricks=True` and `seed=17`.
    When: Calling `session.build_session_runner`.
    Then: Route MLflow URI to `'databricks'` and forward `seed=17`.
    '''
    with unittest.mock.patch('mlflow.set_tracking_uri') as mock_uri, \
         unittest.mock.patch('mlflow.start_run'):
        ctx_db = session.SessionBuildContext(
            device='cpu',
            session_paths=mock_session_paths,
            eval_dataset='val',
            is_databricks=True,
        )
        session.build_session_runner(
            dataspecs=dataspecs,
            model=mock_model,
            config=session_config,
            context=ctx_db,
            session_type='continuous',
        )
        mock_uri.assert_called_with('databricks')

    spy_build = mocker.patch.object(
        session_data,
        'build_dataloaders',
        wraps=session_data.build_dataloaders,
    )
    ctx_seed = session.SessionBuildContext(
        device='cpu',
        session_paths=mock_session_paths,
        eval_dataset='val',
        seed=17,
    )
    session.build_session_runner(
        dataspecs=dataspecs,
        model=mock_model,
        config=session_config,
        context=ctx_seed,
        session_type='continuous',
    )
    assert spy_build.call_args.kwargs['seed'] == 17


# ----- internal helpers
def _make_base_runner_cfg(session_paths):
    '''Build `BaseRunnerConfig` bound to `session_paths` with run identity.'''
    return runner_pkg.BaseRunnerConfig(
        artifacts_paths=session_paths,
        run_record_identity=orch_pkg.RunRecord.build_identity(
            config_dict={'session': {'seed': 42}},
            seed=42,
            deterministic=False,
            environment={'device': 'cpu'},
            framework={
                'landseg_version': 'v0.6.0',
                'git_commit': 'abc',
                'git_dirty': False,
            },
            started_at='2026-01-01T00:00:00',
        ),
    )


class _ObserverStub:
    '''Lightweight observer stub recording session lifecycle events.'''

    tracker_run_id = 'mlflow-run-42'

    def __init__(self) -> None:
        self.calls: list[object] = []

    def clear_calls(self) -> None:
        '''Reset recorded event calls.'''
        self.calls.clear()

    def __getattr__(self, name: str):
        if name == 'on_session_end':
            return lambda status=None: self.calls.append(('on_session_end', status))
        return lambda *args, **kwargs: self.calls.append(name)


class _FixedHeadPredictionModel(torch.nn.Module):
    '''Deterministic model emitting fixed logits for gating verification.'''

    def __init__(self) -> None:
        super().__init__()
        self.spatial_divisor = 16
        self.bias = torch.nn.Parameter(torch.zeros(1))
        self.active_heads: list[str] | None = None
        self.logit_adjust_alpha: float = 1.0

    def set_active_heads(self, active_heads: list[str] | None) -> None:
        '''Set active heads.'''
        self.active_heads = active_heads

    def set_frozen_heads(self, frozen_heads: list[str] | None) -> None:
        '''Ignore frozen heads.'''
        _ = frozen_heads

    def reset_heads(self) -> None:
        '''Reset active heads.'''
        self.active_heads = None

    def set_logit_adjust_alpha(self, alpha: float) -> None:
        '''Record logit adjust alpha.'''
        self.logit_adjust_alpha = alpha

    def forward(self, x, ids_domain=None, vec_domain=None):
        '''Emit fixed logits predicting class 1 on head_1 and 2 on head_2.'''
        _ = ids_domain, vec_domain
        bsz, _, height, width = x.shape
        h1 = torch.zeros((bsz, 2, height, width), dtype=torch.float32)
        h1[:, 0] = 5.0
        h2 = torch.zeros((bsz, 3, height, width), dtype=torch.float32)
        h2[:, 1] = 5.0
        return {'head_1': h1, 'head_2': h2}
