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

'''Unit tests for baseline study runner and execution workflow.'''

# pylint: disable=protected-access

# standard imports
import pathlib
import shutil
import types
import typing
# third-party imports
import omegaconf
import pytest
# local imports
import landseg
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.workflows.study_baseline as study_baseline
import landseg.session as session
import landseg.study as study
import landseg.study.baseline.runner as baseline_runner


# ----- dirty-tree guard tests
def test_run_baseline_rejects_dirty_worktree_unless_allowed(
    tmp_path,
    monkeypatch,
):
    '''
    Given: A dirty git working tree.
    When: Calling `run_baseline` with `allow_dirty=False` vs `True`.
    Then: Fail fast when `allow_dirty=False` and proceed when `True`.
    '''
    monkeypatch.setattr(baseline_runner.runtime, 'is_git_dirty', lambda: True)
    cfg = _make_baseline_config(tmp_path, seeds=[42], allow_dirty=False)

    with pytest.raises(RuntimeError, match='dirty git working tree'):
        study.run_baseline(
            cfg,
            lambda c: _write_fake_completed_run(c, val_score=0.5),
            lambda _cfg, _ckpt: {'iou': 0.5, 'gem': 0.4},
        )

    cfg.study.baseline.allow_dirty = True
    entry = study.run_baseline(
        cfg,
        lambda c: _write_fake_completed_run(c, val_score=0.5),
        lambda _cfg, _ckpt: {'iou': 0.5, 'gem': 0.4},
        entry_id='dirty_allowed',
    )
    assert entry.entry_id == 'dirty_allowed'
    assert len(entry.runs) == 1


# ----- multi-seed & idempotent rerun tests (AC-5 / AC-6)
def test_run_baseline_multi_seed_and_idempotent_rerun(tmp_path, monkeypatch):
    '''
    Given: A 3-seed baseline config.
    When: Executing `run_baseline` twice with identical inputs.
    Then: Train 3 seeds once, evaluate strictly on `'test'`, select
        median seed on validation, and reuse entry on rerun.
    '''
    monkeypatch.setattr(baseline_runner.runtime, 'is_git_dirty', lambda: False)
    cfg = _make_baseline_config(tmp_path, seeds=[11, 22, 33], allow_dirty=False)

    val_scores = {11: 0.40, 22: 0.90, 33: 0.60}
    test_scores = {
        11: {'iou': 0.99, 'gem': 0.98},
        22: {'iou': 0.20, 'gem': 0.19},
        33: {'iou': 0.55, 'gem': 0.50},
    }
    trained_seeds: list[int] = []
    eval_splits: list[str] = []

    def fake_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        seed = int(seed_cfg.session.seed or 0)
        trained_seeds.append(seed)
        return _write_fake_completed_run(seed_cfg, val_score=val_scores[seed])

    def fake_eval(
        eval_cfg: configs.RootConfig,
        _ckpt: pathlib.Path,
    ) -> dict[str, float]:
        eval_splits.append(eval_cfg.session.evaluation.split)
        seed = int(eval_cfg.session.seed or 0)
        return test_scores[seed]

    entry = study.run_baseline(
        cfg,
        fake_runner,
        fake_eval,
        entry_id='entry_v1',
    )
    assert trained_seeds == [11, 22, 33]
    assert eval_splits == ['test', 'test', 'test']
    # Validation median of [0.40, 0.90, 0.60] is seed 33 (0.60).
    assert entry.representative_run['seed'] == 33
    assert entry.metrics_summary['iou']['n'] == 3
    assert entry.metrics_summary['gem']['n'] == 3

    rerun = study.run_baseline(cfg, fake_runner, fake_eval, entry_id='ignored')
    assert rerun.entry_id == entry.entry_id
    assert trained_seeds == [11, 22, 33]
    assert eval_splits == ['test', 'test', 'test']


# ----- partial-seed interruption resumption tests (AC-6)
def test_run_baseline_resumes_partial_completed_seeds(tmp_path, monkeypatch):
    '''
    Given: A 3-seed baseline interrupted after completing 2 seeds.
    When: Re-running `run_baseline` with the same config.
    Then: Reuse the 2 colliding runs and train only seed 3.
    '''
    monkeypatch.setattr(baseline_runner.runtime, 'is_git_dirty', lambda: False)
    cfg = _make_baseline_config(tmp_path, seeds=[10, 20, 30], allow_dirty=False)

    first_pass_seeds: list[int] = []

    def interrupt_third_runner(
        seed_cfg: configs.RootConfig,
    ) -> artifacts.SessionPaths:
        seed = int(seed_cfg.session.seed or 0)
        first_pass_seeds.append(seed)
        if seed == 30:
            raise RuntimeError('simulated crash on seed 30')
        return _write_fake_completed_run(seed_cfg, val_score=0.5 + 0.01 * seed)

    with pytest.raises(RuntimeError, match='simulated crash on seed 30'):
        study.run_baseline(
            cfg,
            interrupt_third_runner,
            lambda _cfg, _ckpt: {'iou': 0.5, 'gem': 0.4},
        )
    assert first_pass_seeds == [10, 20, 30]
    cat_dir = pathlib.Path(cfg.study.baseline.catalog_dpath or '')
    cat = study.BaselineCatalog(artifacts.CatalogPaths(root=cat_dir))
    assert cat.list_entries() == []

    second_pass_seeds: list[int] = []

    def resume_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        seed = int(seed_cfg.session.seed or 0)
        second_pass_seeds.append(seed)
        return _write_fake_completed_run(seed_cfg, val_score=0.5 + 0.01 * seed)

    entry = study.run_baseline(
        cfg,
        resume_runner,
        lambda _cfg, _ckpt: {'iou': 0.5, 'gem': 0.4},
        entry_id='resumed_entry',
    )
    assert second_pass_seeds == [30]
    assert [r['seed'] for r in entry.runs] == [10, 20, 30]


# ----- curriculum mode & workflow adapter tests
def test_run_baseline_supports_curriculum_mode(tmp_path, monkeypatch):
    '''
    Given: A baseline config with `session.mode == 'curriculum'`.
    When: Calling `study.run_baseline`.
    Then: Validate config and pass curriculum mode to runner builder.
    '''
    monkeypatch.setattr(baseline_runner.runtime, 'is_git_dirty', lambda: False)
    cfg = _make_baseline_config(
        tmp_path,
        seeds=[42],
        allow_dirty=False,
        mode='curriculum',
    )
    seen_modes: list[str] = []

    def cur_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        seen_modes.append(seed_cfg.session.mode)
        return _write_fake_completed_run(seed_cfg, val_score=0.75)

    entry = study.run_baseline(
        cfg,
        cur_runner,
        lambda _cfg, _ckpt: {'iou': 0.70, 'gem': 0.65},
        entry_id='curriculum_entry',
    )
    assert seen_modes == ['curriculum']
    assert entry.entry_id == 'curriculum_entry'


def test_execute_study_baseline_delegates_to_run_baseline(
    tmp_path,
    monkeypatch,
):
    '''
    Given: A baseline `RootConfig`.
    When: Calling `execute_study_baseline`.
    Then: Delegate to `study.run_baseline` and return entry `as_dict`.
    '''
    cfg = _make_baseline_config(tmp_path, seeds=[42], allow_dirty=True)
    captured: dict[str, typing.Any] = {}
    stub = types.SimpleNamespace(
        as_dict={'entry_id': 'stub_01', 'baseline_name': 'unet_baseline'}
    )

    def fake_run_baseline(
        passed_cfg,
        runner_fn,
        eval_fn,
        *,
        entry_id=None,
        created_at=None,
    ):
        captured['cfg'] = passed_cfg
        captured['runner_fn'] = runner_fn
        captured['eval_fn'] = eval_fn
        captured['entry_id'] = entry_id
        captured['created_at'] = created_at
        return stub

    monkeypatch.setattr(study_baseline.study, 'run_baseline', fake_run_baseline)

    result = study_baseline.execute_study_baseline(cfg, entry_id='stub_01')
    assert result == {'entry_id': 'stub_01', 'baseline_name': 'unet_baseline'}
    assert captured['cfg'] is cfg
    assert callable(captured['runner_fn'])
    assert callable(captured['eval_fn'])
    assert captured['entry_id'] == 'stub_01'


def test_extract_eval_metrics_validation():
    '''
    Given: Persisted `evaluation.json` dictionary payloads.
    When: Extracting metrics via `_extract_eval_metrics`.
    Then: Read `target_metrics`/`mtl_metrics` and raise if missing.
    '''
    payload = {
        'target_metrics': {'iou': 0.61, 'gem': 0.58},
        'mtl_metrics': {'gem': 0.58},
    }
    extracted = study_baseline._extract_eval_metrics(payload, ['iou', 'gem'])
    assert extracted == {'iou': 0.61, 'gem': 0.58}

    with pytest.raises(
        artifacts.ArtifactError,
        match='missing requested metric',
    ):
        study_baseline._extract_eval_metrics(payload, ['iou', 'nonexistent'])


# ----- candidate promotion tests (AC-3 / AC-5)
def test_run_baseline_promotes_sweep_trial_without_live_optuna_db(
    tmp_path,
    monkeypatch,
):
    '''
    Given: An anchor baseline (`anchor_01`, `num_epochs=1`), a 2-trial
        sweep persisted to `SweepPaths`, and deleted `optuna.db` + trial
        run folders.
    When: Running `study.run_baseline` with `source_sweep_study` set.
    Then: Reconstruct winning trial params via `SweepSummary`, preserve
        confirmation epoch schedule (`num_epochs=8`), auto-link
        `supersedes='anchor_01'`, and record `source_sweep` (AC-5).
    '''
    monkeypatch.setattr(baseline_runner.runtime, 'is_git_dirty', lambda: False)
    anchor_cfg = _make_baseline_config(tmp_path, seeds=[42, 43])
    anchor_entry = study.run_baseline(
        anchor_cfg,
        lambda c: _write_fake_completed_run(c, val_score=0.60),
        lambda _cfg, _ckpt: {'iou': 0.58, 'gem': 0.52},
        entry_id='anchor_01',
    )

    exp_root = tmp_path / 'exp'
    db_fpath = tmp_path / 'ephemeral_optuna.db'
    trial_scratch = tmp_path / 'trial_scratch_runs'
    _persist_anchored_sweep_fixture(
        exp_root=exp_root,
        anchor_entry_id=anchor_entry.entry_id,
        catalog_dpath=pathlib.Path(anchor_cfg.study.baseline.catalog_dpath or ''),
        db_fpath=db_fpath,
        trial_results_root=trial_scratch,
    )

    # Simulate ephemeral Databricks `/tmp/optuna.db` & scratch cleanup (AC-5)
    db_fpath.unlink()
    shutil.rmtree(trial_scratch)

    promo_cfg = _make_baseline_config(tmp_path, seeds=[42, 43])
    promo_cfg.models.model_body = 'unet'
    promo_cfg.session.orchestration.single_phase.num_epochs = 8
    promo_cfg.study.baseline.name = 'unet_promoted'
    promo_cfg.study.baseline.comparison_class = 'tuning_experiment'
    promo_cfg.study.baseline.source_sweep_study = 'sweep_promo'

    seen_lrs: list[float] = []
    seen_epochs: list[int] = []

    def promo_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        seen_lrs.append(seed_cfg.session.engine_optim.lr)
        seen_epochs.append(
            seed_cfg.session.orchestration.single_phase.num_epochs
        )
        return _write_fake_completed_run(seed_cfg, val_score=0.78)

    promoted_entry = study.run_baseline(
        promo_cfg,
        promo_runner,
        lambda _cfg, _ckpt: {'iou': 0.72, 'gem': 0.66},
        entry_id='promoted_01',
    )
    assert seen_epochs == [8, 8]
    assert len(set(seen_lrs)) == 1
    assert promoted_entry.supersedes == 'anchor_01'
    assert promoted_entry.comparison_class == 'tuning_experiment'
    assert promoted_entry.source_sweep is not None
    assert promoted_entry.source_sweep['study_name'] == 'sweep_promo'
    assert promoted_entry.source_sweep['anchor_entry_id'] == 'anchor_01'

    # `use_trial_schedule=True` adopts trial's 2-epoch schedule & explicit trial #0
    promo_cfg.study.baseline.use_trial_schedule = True
    promo_cfg.study.baseline.source_trial_number = 0
    hydrated, src_meta = study.resolve_promoted_baseline_config(promo_cfg)
    assert hydrated.session.orchestration.single_phase.num_epochs == 2
    assert src_meta is not None and src_meta['trial_number'] == 0


def test_resolve_promoted_baseline_config_rejects_parity_violations(
    tmp_path,
    monkeypatch,
):
    '''
    Given: A persisted `SweepSummary` under `exp_root`.
    When: Promoting with nonexistent trial, mismatched metric, or mutated
        prepared dataset splits.
    Then: Fail fast with `ArtifactError` before training (AC-3).
    '''
    monkeypatch.setattr(baseline_runner.runtime, 'is_git_dirty', lambda: False)
    anchor_cfg = _make_baseline_config(tmp_path, seeds=[42])
    anchor_entry = study.run_baseline(
        anchor_cfg,
        lambda c: _write_fake_completed_run(c, val_score=0.60),
        lambda _cfg, _ckpt: {'iou': 0.58, 'gem': 0.52},
        entry_id='anchor_p',
    )
    _persist_anchored_sweep_fixture(
        exp_root=tmp_path / 'exp',
        anchor_entry_id=anchor_entry.entry_id,
        catalog_dpath=pathlib.Path(anchor_cfg.study.baseline.catalog_dpath or ''),
        db_fpath=tmp_path / 'p.db',
        trial_results_root=tmp_path / 'p_runs',
    )

    bad_trial_cfg = _make_baseline_config(tmp_path, seeds=[42])
    bad_trial_cfg.study.baseline.source_sweep_study = 'sweep_promo'
    bad_trial_cfg.study.baseline.source_trial_number = 99
    with pytest.raises(artifacts.ArtifactError, match='Completed trial 99'):
        study.resolve_promoted_baseline_config(bad_trial_cfg)

    bad_metric_cfg = _make_baseline_config(tmp_path, seeds=[42])
    bad_metric_cfg.study.baseline.source_sweep_study = 'sweep_promo'
    bad_metric_cfg.study.baseline.selection_metric = 'gem'
    with pytest.raises(artifacts.ArtifactError, match='selection_metric'):
        study.resolve_promoted_baseline_config(bad_metric_cfg)

    splits_fp = (
        tmp_path / 'exp' / 'artifacts' / 'prepared_data'
        / 'block_splits_prepared.json'
    )
    artifacts.Controller[dict](splits_fp).persist({'train': ['changed']})
    bad_data_cfg = _make_baseline_config(tmp_path, seeds=[42], reset_prep=False)
    bad_data_cfg.study.baseline.source_sweep_study = 'sweep_promo'
    with pytest.raises(artifacts.ArtifactError, match='data_identity'):
        study.resolve_promoted_baseline_config(bad_data_cfg)


# ----- private helpers
def _make_baseline_config(
    tmp_path: pathlib.Path,
    *,
    seeds: list[int] | None = None,
    allow_dirty: bool = True,
    mode: str = 'continuous',
    reset_prep: bool = True,
) -> configs.RootConfig:
    '''Build a validated `study-baseline` RootConfig in `tmp_path`.'''
    exp_root = tmp_path / 'exp'
    prep_root = exp_root / 'artifacts' / 'prepared_data'
    prep_root.mkdir(parents=True, exist_ok=True)
    if reset_prep:
        artifacts.Controller[dict](prep_root / 'report.json').persist({
            'status': 'SUCCESS'
        })
        splits_fp = prep_root / 'block_splits_prepared.json'
        artifacts.Controller[dict](splits_fp).persist({
            'train': ['b0'],
            'val': ['b1'],
            'test': ['b2'],
        })
        artifacts.Controller[dict](prep_root / 'schema.json').persist({
            'schema_id': 'dataset_schema/v1',
        })

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.command = 'study-baseline'
    schema.execution.exp_root = str(exp_root)
    schema.data.preparation.output_dpath = str(prep_root)
    schema.session.output_dpath = str(exp_root / 'results')
    schema.session.mode = mode
    orch = schema.session.orchestration
    if mode == 'curriculum':
        orch.curriculum.schema = 'baseline'
        orch.curriculum.baseline.phases[0].num_epochs = 1
        orch.monitor.allow_early_stop = False
    else:
        orch.curriculum.single.phases[0].num_epochs = 1
    schema.study.baseline.name = 'unet_baseline'
    schema.study.baseline.seeds = seeds if seeds is not None else [42, 43, 44]
    schema.study.baseline.selection_metric = 'iou'
    schema.study.baseline.evaluation_metrics = ['iou', 'gem']
    schema.study.baseline.representative_policy = 'median_seed'
    schema.study.baseline.allow_dirty = allow_dirty
    schema.study.baseline.catalog_dpath = str(exp_root / 'catalog')
    return typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )


def _write_fake_completed_run(
    seed_cfg: configs.RootConfig,
    *,
    val_score: float,
) -> artifacts.SessionPaths:
    '''Persist a synthetic COMPLETED run matching `seed_cfg`.'''
    artifact_paths = artifacts.ArtifactPaths.from_config(seed_cfg)
    run_paths = artifacts.SessionPaths.allocate_run(
        artifact_paths.session.root
    )
    run_paths.init_pipeline_folders()
    ckpt_fpath = run_paths.checkpoints / 'model_best.pt'
    ckpt_fpath.write_bytes(b'fake-checkpoint')
    identity = session.RunRecord.build_identity(
        config_dict=seed_cfg.as_dict,
        seed=seed_cfg.session.seed,
        deterministic=seed_cfg.session.deterministic,
        preparation_paths=artifact_paths.data_preparation,
        environment={'device': 'cpu'},
        framework={
            'landseg_version': landseg.__version__,
            'git_commit': 'abc123',
            'git_dirty': False,
        },
        started_at='2026-01-01T00:00:00',
    )
    rec = session.RunRecord.start(
        run=run_paths,
        identity=identity,
        selection_metric_name=seed_cfg.study.baseline.selection_metric,
    )
    rec.finalize(
        status='COMPLETED',
        final_checkpoint=ckpt_fpath,
        selection_metric_value=val_score,
        completed_at='2026-01-01T00:01:00',
    )
    return run_paths


def _persist_anchored_sweep_fixture(
    *,
    exp_root: pathlib.Path,
    anchor_entry_id: str,
    catalog_dpath: pathlib.Path,
    db_fpath: pathlib.Path,
    trial_results_root: pathlib.Path,
) -> study.SweepSummary:
    '''Run a synthetic 2-trial anchored sweep and persist `SweepSummary`.'''
    sweep_cfg = configs.RootConfig(command='study-sweep')
    sweep_cfg.execution.exp_root = str(exp_root)
    sweep_cfg.data.preparation.output_dpath = str(
        exp_root / 'artifacts' / 'prepared_data'
    )
    sweep_cfg.session.output_dpath = str(trial_results_root)
    sweep_cfg.session.orchestration.single_phase.num_epochs = 2
    sweep_cfg.study.sweep.study_name = 'sweep_promo'
    sweep_cfg.study.sweep.storage = f'sqlite:///{db_fpath.as_posix()}'
    sweep_cfg.study.sweep.preset_name = 'base'
    sweep_cfg.study.sweep.n_trials = 2
    sweep_cfg.study.sweep.baseline_entry_id = anchor_entry_id
    sweep_cfg.study.sweep.catalog_dpath = str(catalog_dpath)

    scores = [0.64, 0.79]
    idx = {'i': 0}

    def builder(_trial_cfg: configs.RootConfig):
        run = artifacts.SessionPaths.allocate_run(
            trial_results_root
        ).init_pipeline_folders()
        score = scores[idx['i']]
        idx['i'] += 1

        def runner():
            last_pt = run.last_checkpoint('s')
            last_pt.write_bytes(b'last')
            best_pt = run.best_checkpoint('s')
            best_pt.write_bytes(b'best')
            cat = session.CheckpointCatalog(run=run)
            cat.record_save(
                's',
                last_fpath=last_pt,
                epoch=1,
                best_fpath=best_pt,
                metric=score,
            )
            cat.mark_phase_completed('s')
            cat.persist()
            yield types.SimpleNamespace(
                val_metrics_value=score,
                epoch_in_phase=1,
                as_dict={'epoch_in_phase': 1},
            )

        return run.step_results, runner

    opt_study = study.run_sweep(builder, sweep_cfg)
    art = artifacts.ArtifactPaths.from_config(sweep_cfg)
    summary = study.build_sweep_summary(
        opt_study,
        sweep_cfg,
        sweeps_root=art.sweeps.root,
    )
    study.persist_sweep_artifacts(summary, opt_study, art.sweeps)
    backend = getattr(opt_study._storage, '_backend', opt_study._storage)
    engine = getattr(backend, 'engine', None)
    if engine is not None:
        engine.dispose()
    del opt_study
    return summary
