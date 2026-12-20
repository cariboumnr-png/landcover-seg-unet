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

'''Boundary contract tests for `landseg.study` (ARCHITECTURE.md §4.12).'''

# standard imports
import pathlib
import statistics
import types
import typing
# third-party imports
import optuna
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.runtime as runtime
import landseg.session as session
import landseg.study as study


# ----- baseline catalog and entry comparison
def test_catalog_append_computes_metrics_and_matches_entry(tmp_path):
    '''
    Given: Three completed multi-seed runs with distinct validation scores.
    When: Appending a catalog entry and querying `get`, `resolve_entry_config`,
        and `find_matching_entry`.
    Then: Compute mean/std, pick validation median seed, and match specs.
    '''
    exp_root = tmp_path / 'exp'
    cat_paths = artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    catalog = study.BaselineCatalog(cat_paths)

    r42 = _make_completed_run(exp_root / 'sessions', seed=42, val_metric=0.72)
    r43 = _make_completed_run(exp_root / 'sessions', seed=43, val_metric=0.80)
    r44 = _make_completed_run(exp_root / 'sessions', seed=44, val_metric=0.86)

    entry = _append_catalog_entry(
        catalog,
        entry_id='base_v1',
        baseline_name='unet_base',
        spec_fingerprint='spec_fp_1',
        evaluation_metrics=['iou', 'gem'],
        seed_evaluations=[
            (r42, {'iou': 0.99, 'gem': 0.90}),
            (r43, {'iou': 0.50, 'gem': 0.75}),
            (r44, {'iou': 0.51, 'gem': 0.85}),
        ],
        created_at='2026-01-01T01:00:00',
    )
    assert isinstance(entry, study.BaselineCatalogEntry)
    assert entry.schema_id == 'baseline_catalog_entry/v0.2.0'
    assert entry.representative_run['seed'] == 43
    assert entry.representative_run['run_folder'] == '../../sessions/run_0002'
    exp_mean = pytest.approx(statistics.fmean([0.99, 0.50, 0.51]))
    exp_std = pytest.approx(statistics.stdev([0.99, 0.50, 0.51]))
    assert entry.metrics_summary['iou']['mean'] == exp_mean
    assert entry.metrics_summary['iou']['std'] == exp_std
    assert catalog.get('base_v1').as_dict == entry.as_dict
    assert catalog.resolve_entry_config(entry) == {
        'models': {'ch': 8},
        'session': {'device': 'cpu'},
    }
    rep_paths, rep_rel, rep_ckpt = catalog.resolve_representative_run(entry)
    assert rep_rel == '../../sessions/run_0002'
    assert rep_paths.effective_run_folder == r43.effective_run_folder
    assert rep_ckpt.is_file()

    match = catalog.find_matching_entry(
        spec_fingerprint='spec_fp_1',
        data_identity=entry.data_identity,
        framework_version='v0.7.0',
    )
    assert match is not None
    assert match.entry_id == 'base_v1'


def test_catalog_resolves_legacy_v010_entry_config(tmp_path):
    '''
    Given: A persisted v0.1.0 catalog entry lacking `resolved_config`.
    When: Loading via `BaselineCatalog.get` and `resolve_entry_config`.
    Then: Fall back to the representative run record configuration.
    '''
    exp_root = tmp_path / 'exp'
    cat_paths = artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    catalog = study.BaselineCatalog(cat_paths)
    run = _make_completed_run(exp_root / 'sessions', seed=42, val_metric=0.80)
    entry = _append_catalog_entry(
        catalog,
        entry_id='base_v2',
        seed_evaluations=[(run, {'iou': 0.75})],
    )

    legacy_payload = entry.as_dict
    legacy_payload['schema_id'] = 'baseline_catalog_entry/v0.1.0'
    legacy_payload['entry_id'] = 'legacy_v1'
    legacy_payload.pop('resolved_config', None)
    legacy_payload.pop('source_sweep', None)
    artifacts.Controller[dict](
        cat_paths.entry_fpath('legacy_v1'),
        schema_id='baseline_catalog_entry/v0.1.0',
    ).persist(legacy_payload)

    loaded_legacy = catalog.get('legacy_v1')
    assert loaded_legacy.resolved_config is None
    assert catalog.resolve_entry_config(loaded_legacy) == {
        'models': {'ch': 8},
        'session': {'device': 'cpu'},
    }


def test_catalog_append_enforces_invariants(tmp_path):
    '''
    Given: Runs violating config parity, status, supersedes, or uniqueness.
    When: Calling `BaselineCatalog.append`.
    Then: Raise `ArtifactError` for each invariant violation.
    '''
    exp_root = tmp_path / 'exp'
    sessions_root = exp_root / 'sessions'
    cat = study.BaselineCatalog(
        artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    )
    b42 = _make_completed_run(sessions_root, seed=42, val_metric=0.60)
    r_diff_cfg = _make_completed_run(
        sessions_root,
        seed=44,
        val_metric=0.75,
        config_override={'session': {'seed': 44}, 'models': {'ch': 16}},
    )
    r_failed = _make_completed_run(
        sessions_root,
        seed=45,
        val_metric=0.50,
        status='FAILED',
    )

    with pytest.raises(artifacts.ArtifactError, match='config_fingerprint'):
        _append_catalog_entry(
            cat,
            entry_id='bad_cfg',
            seed_evaluations=[(b42, {'iou': 0.7}), (r_diff_cfg, {'iou': 0.8})],
        )
    with pytest.raises(artifacts.ArtifactError, match='COMPLETED'):
        _append_catalog_entry(
            cat,
            entry_id='bad_status',
            seed_evaluations=[(r_failed, {'iou': 0.5})],
        )
    with pytest.raises(artifacts.ArtifactError, match='not found'):
        _append_catalog_entry(
            cat,
            entry_id='bad_super',
            comparison_class='framework_regression',
            seed_evaluations=[(b42, {'iou': 0.7})],
            supersedes='missing',
        )

    _append_catalog_entry(
        cat,
        entry_id='ref_01',
        seed_evaluations=[(b42, {'iou': 0.50})],
    )
    with pytest.raises(artifacts.ArtifactError, match='append-only'):
        _append_catalog_entry(
            cat,
            entry_id='ref_01',
            seed_evaluations=[(b42, {'iou': 0.50})],
        )


def test_catalog_validation_summary_and_entry_comparison(tmp_path):
    '''
    Given: Reference and superseding candidate entries in `BaselineCatalog`.
    When: Calling `summarize_entry_validation` and `compare_entries`.
    Then: Summarize selection metric only and compute directional deltas.
    '''
    exp_root = tmp_path / 'exp'
    sessions_root = exp_root / 'sessions'
    cat = study.BaselineCatalog(
        artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    )
    b42 = _make_completed_run(sessions_root, seed=42, val_metric=0.60)
    b43 = _make_completed_run(sessions_root, seed=43, val_metric=0.70)
    ref_entry = _append_catalog_entry(
        cat,
        entry_id='ref_01',
        spec_fingerprint='fp_ref',
        evaluation_metrics=['iou', 'gem'],
        seed_evaluations=[
            (b42, {'iou': 0.50, 'gem': 0.40}),
            (b43, {'iou': 0.60, 'gem': 0.50}),
        ],
    )

    val_summary = study.summarize_entry_validation(ref_entry)
    assert val_summary['mean'] == pytest.approx(0.65)
    assert 'gem' not in val_summary

    c42 = _make_completed_run(
        sessions_root,
        seed=42,
        val_metric=0.75,
        config_override={'session': {'seed': 42}, 'models': {'ch': 16}},
    )
    c43 = _make_completed_run(
        sessions_root,
        seed=43,
        val_metric=0.81,
        config_override={'session': {'seed': 43}, 'models': {'ch': 16}},
    )
    cand_entry = _append_catalog_entry(
        cat,
        entry_id='cand_01',
        baseline_name='tuned',
        spec_fingerprint='fp_cand',
        comparison_class='tuning_experiment',
        evaluation_metrics=['iou', 'gem'],
        seed_evaluations=[
            (c42, {'iou': 0.62, 'gem': 0.38}),
            (c43, {'iou': 0.68, 'gem': 0.42}),
        ],
        supersedes='ref_01',
    )
    cmp_max = study.compare_entries(cand_entry, ref_entry, track_mode='max')
    assert cmp_max['metrics']['iou']['mean_delta'] == pytest.approx(0.10)
    assert cmp_max['metrics']['iou']['improved'] is True
    assert cmp_max['metrics']['gem']['improved'] is False
    cmp_min = study.compare_entries(cand_entry, ref_entry, track_mode='min')
    assert cmp_min['metrics']['gem']['improved'] is True


# ----- baseline anchored sweeps and presets
def test_resolve_sweep_anchor_and_parity_guards(tmp_path):
    '''
    Given: A persisted anchor baseline and anchored sweep configs.
    When: Calling `resolve_sweep_anchor`.
    Then: Inherit model/session hypothesis without clobbering schedule and
        reject metric, direction, or data identity mismatches.
    '''
    exp_root = tmp_path / 'exp'
    entry = _create_anchor_entry(exp_root, baseline_epochs=10)

    sweep_cfg = configs.RootConfig(command='study-sweep')
    sweep_cfg.execution.exp_root = str(exp_root)
    sweep_cfg.session.orchestration.single_phase.num_epochs = 3
    sweep_cfg.study.sweep.baseline_entry_id = entry.entry_id
    sweep_cfg.study.sweep.inherit_baseline = True

    hydrated, anchor = study.resolve_sweep_anchor(sweep_cfg)
    assert anchor is not None
    assert hydrated.models.model_body == 'unetpp'
    assert hydrated.models.unet_backbone_config.body.base_ch == 32
    assert hydrated.session.seed == 43
    assert hydrated.session.orchestration.single_phase.num_epochs == 3
    assert anchor.schedule_matched is False

    sweep_cfg.session.orchestration.single_phase.num_epochs = 10
    _, matched = study.resolve_sweep_anchor(sweep_cfg)
    assert matched is not None
    assert matched.schedule_matched

    bad_metric = configs.RootConfig(command='study-sweep')
    bad_metric.execution.exp_root = str(exp_root)
    bad_metric.study.sweep.baseline_entry_id = entry.entry_id
    bad_metric.study.sweep.inherit_baseline = False
    bad_metric.study.sweep.selection_metric = 'gem'
    with pytest.raises(artifacts.ArtifactError, match='selection_metric'):
        study.resolve_sweep_anchor(bad_metric)

    prep = artifacts.ArtifactPaths.from_exp_root(exp_root).data_preparation
    artifacts.Controller[dict](prep.splits_prepared_blocks).persist({
        'train': ['mutated'],
    })
    with pytest.raises(artifacts.ArtifactError, match='data_identity'):
        study.resolve_sweep_anchor(sweep_cfg)


def test_apply_trial_params_replay_and_failures():
    '''
    Given: `RootConfig` and trial parameter dicts for `'quick'` / `'capacity'`.
    When: Replaying parameters via `study.apply_trial_params`.
    Then: Reconstruct exact mutations or raise `ArtifactError`.
    '''
    base_cfg = configs.RootConfig(command='study-sweep')
    base_cfg.study.sweep.selection_metric = 'gem'
    base_cfg.study.sweep.direction = 'minimize'

    replayed = study.apply_trial_params(
        base_cfg.as_dict,
        'quick',
        {
            'optimizer.lr': 2e-3,
            'optimizer.weight_decay': 1e-4,
            'data.batch_size': 32,
            'runtime.use_amp': False,
        },
    )
    assert replayed.session.engine_optim.lr == pytest.approx(2e-3)
    assert replayed.session.dataloader.batch_size == 32
    assert replayed.session.orchestration.monitor.metric_name == 'gem'
    assert replayed.session.orchestration.monitor.track_mode == 'min'

    with pytest.raises(artifacts.ArtifactError, match='Unknown sweep preset'):
        study.apply_trial_params(base_cfg, 'unknown_preset', {})
    with pytest.raises(artifacts.ArtifactError, match='Failed to replay'):
        study.apply_trial_params(base_cfg, 'base', {'optim.lr': 1e-3})


# ----- sweep summary envelopes and trial ranking
def test_run_sweep_and_summary_round_trip(tmp_path):
    '''
    Given: An anchored 2-trial sweep configuration and runner builder.
    When: Running `run_sweep`, `build_sweep_summary`,
        `persist_sweep_artifacts`, and `load_sweep_summary`.
    Then: Persist trials table and `SweepSummary` without test leakage.
    '''
    exp_root = tmp_path / 'exp'
    entry = _create_anchor_entry(exp_root, baseline_epochs=4)
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    storage_uri = f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}"

    sweep_cfg = configs.RootConfig(command='study-sweep')
    sweep_cfg.execution.exp_root = str(exp_root)
    sweep_cfg.session.orchestration.single_phase.num_epochs = 2
    sweep_cfg.study.sweep.study_name = 'anchored_s1'
    sweep_cfg.study.sweep.storage = storage_uri
    sweep_cfg.study.sweep.preset_name = 'base'
    sweep_cfg.study.sweep.n_trials = 2
    sweep_cfg.study.sweep.baseline_entry_id = entry.entry_id

    scores = [0.71, 0.83]
    opt_study = study.run_sweep(
        _make_anchored_sweep_builder(art.session.root, scores),
        sweep_cfg,
    )
    assert opt_study.trials[0].value == pytest.approx(0.71)
    assert opt_study.trials[1].value == pytest.approx(0.83)

    summary = study.build_sweep_summary(
        opt_study,
        sweep_cfg,
        sweeps_root=art.sweeps.root,
    )
    written = study.persist_sweep_artifacts(summary, opt_study, art.sweeps)
    assert written['summary'] == art.sweeps.summary('anchored_s1')
    assert written['trials_table'] is not None
    assert written['trials_table'].is_file()

    loaded = study.load_sweep_summary(art.sweeps, 'anchored_s1')
    assert loaded.best_trial is not None
    assert loaded.best_trial['value'] == pytest.approx(0.83)
    assert loaded.best_trial['delta_vs_baseline_mean'] == pytest.approx(0.08)
    assert loaded.baseline_anchor is not None
    assert 'metrics_summary' not in loaded.baseline_anchor


def test_rank_trials_respects_study_direction(tmp_path):
    '''
    Given: Minimize and maximize Optuna studies in SQLite storage.
    When: Calling `study.rank_trials`.
    Then: Order trial summaries ascending for minimize and descending for max.
    '''
    rank_uri = f"sqlite:///{(tmp_path / 'rank.db').as_posix()}"
    min_s = optuna.create_study(
        study_name='min_s',
        storage=rank_uri,
        direction='minimize',
    )
    min_s.optimize(lambda t: [0.40, 0.12, 0.25][t.number], n_trials=3)
    assert [r['value'] for r in study.rank_trials('min_s', rank_uri)] == [
        0.12,
        0.25,
        0.40,
    ]
    max_s = optuna.create_study(
        study_name='max_s',
        storage=rank_uri,
        direction='maximize',
    )
    max_s.optimize(lambda t: [0.40, 0.88, 0.25][t.number], n_trials=3)
    assert [r['value'] for r in study.rank_trials('max_s', rank_uri)] == [
        0.88,
        0.40,
        0.25,
    ]


# ----- candidate promotion and baseline runner
def test_run_baseline_blocks_dirty_git_tree(tmp_path, monkeypatch):
    '''
    Given: A dirty git working tree and `allow_dirty=False`.
    When: Calling `study.run_baseline`.
    Then: Abort immediately with a `RuntimeError`.
    '''
    monkeypatch.setattr(runtime, 'is_git_dirty', lambda: True)
    dirty_cfg = _make_baseline_config(tmp_path, seeds=[42], allow_dirty=False)
    with pytest.raises(RuntimeError, match='dirty git working tree'):
        study.run_baseline(
            dirty_cfg,
            lambda c: _write_fake_completed_run(c, val_score=0.5),
            lambda _cfg, _ckpt: {'iou': 0.5, 'gem': 0.4},
        )


def test_run_baseline_resumes_interrupted_seeds(tmp_path, monkeypatch):
    '''
    Given: A 3-seed baseline run that crashes on the third seed.
    When: Re-running `study.run_baseline` with the same config.
    Then: Execute only the missing seed and assemble all three runs.
    '''
    monkeypatch.setattr(runtime, 'is_git_dirty', lambda: False)
    cfg = _make_baseline_config(tmp_path, seeds=[10, 20, 30], allow_dirty=False)

    def crash_third(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        if seed_cfg.session.seed == 30:
            raise RuntimeError('crash seed 30')
        return _write_fake_completed_run(seed_cfg, val_score=0.6)

    with pytest.raises(RuntimeError, match='crash seed 30'):
        study.run_baseline(
            cfg,
            crash_third,
            lambda _c, _k: {'iou': 0.5, 'gem': 0.4},
        )

    resumed_seeds: list[int] = []

    def resume_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        resumed_seeds.append(int(seed_cfg.session.seed or 0))
        return _write_fake_completed_run(seed_cfg, val_score=0.7)

    anchor_entry = study.run_baseline(
        cfg,
        resume_runner,
        lambda _c, _k: {'iou': 0.58, 'gem': 0.52},
        entry_id='anchor_01',
    )
    assert resumed_seeds == [30]
    assert [r['seed'] for r in anchor_entry.runs] == [10, 20, 30]


def test_run_baseline_promotes_sweep_and_overrides_schedule(
    tmp_path,
    monkeypatch,
):
    '''
    Given: An anchor baseline entry and a persisted `SweepSummary` envelope.
    When: Promoting via `run_baseline` and `resolve_promoted_baseline_config`.
    Then: Link `supersedes`/`source_sweep` without live Optuna DB, apply
        `use_trial_schedule`, and reject missing trial numbers.
    '''
    monkeypatch.setattr(runtime, 'is_git_dirty', lambda: False)
    anchor_cfg = _make_baseline_config(tmp_path, seeds=[10], allow_dirty=False)
    anchor_entry = study.run_baseline(
        anchor_cfg,
        lambda c: _write_fake_completed_run(c, val_score=0.7),
        lambda _c, _k: {'iou': 0.58, 'gem': 0.52},
        entry_id='anchor_01',
    )

    exp_root = tmp_path / 'exp'
    _persist_anchored_sweep(
        exp_root=exp_root,
        anchor_entry_id=anchor_entry.entry_id,
        catalog_dpath=pathlib.Path(
            anchor_cfg.study.baseline.catalog_dpath or ''
        ),
        db_fpath=tmp_path / 'ephemeral.db',
    )

    promo_cfg = _make_baseline_config(tmp_path, seeds=[42, 43])
    promo_cfg.session.orchestration.single_phase.num_epochs = 8
    promo_cfg.study.baseline.name = 'unet_promoted'
    promo_cfg.study.baseline.comparison_class = 'tuning_experiment'
    promo_cfg.study.baseline.source_sweep_study = 'sweep_promo'
    promo_cfg.study.sweep.storage = 'sqlite:///nonexistent_ephemeral.db'

    seen_epochs: list[int] = []

    def promo_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        seen_epochs.append(
            seed_cfg.session.orchestration.single_phase.num_epochs
        )
        return _write_fake_completed_run(seed_cfg, val_score=0.78)

    promoted = study.run_baseline(
        promo_cfg,
        promo_runner,
        lambda _c, _k: {'iou': 0.72, 'gem': 0.66},
        entry_id='promoted_01',
    )
    assert seen_epochs == [8, 8]
    assert promoted.supersedes == 'anchor_01'
    assert promoted.source_sweep is not None
    assert promoted.source_sweep['study_name'] == 'sweep_promo'

    promo_cfg.study.baseline.use_trial_schedule = True
    promo_cfg.study.baseline.source_trial_number = 0
    hydrated, src_meta = study.resolve_promoted_baseline_config(promo_cfg)
    assert hydrated.session.orchestration.single_phase.num_epochs == 2
    assert src_meta is not None
    assert src_meta['trial_number'] == 0

    promo_cfg.study.baseline.source_trial_number = 99
    with pytest.raises(artifacts.ArtifactError, match='Completed trial 99'):
        study.resolve_promoted_baseline_config(promo_cfg)


# ----- private helpers
def _append_catalog_entry(
    catalog: study.BaselineCatalog,
    *,
    entry_id: str,
    seed_evaluations: list[tuple[artifacts.SessionPaths, dict[str, float]]],
    **overrides: typing.Any,
) -> study.BaselineCatalogEntry:
    '''Append a catalog entry with sensible defaults and overrides.'''
    params: dict[str, typing.Any] = {
        'entry_id': entry_id,
        'baseline_name': 'base',
        'spec_fingerprint': 'fp',
        'comparison_class': 'data_baseline',
        'representative_policy': 'median_seed',
        'selection_metric': 'iou',
        'evaluation_metrics': ['iou'],
        'seed_evaluations': seed_evaluations,
    }
    params.update(overrides)
    return catalog.append(**params)


def _make_completed_run(
    sessions_root: pathlib.Path,
    *,
    seed: int,
    val_metric: float,
    config_override: dict | None = None,
    status: str = 'COMPLETED',
) -> artifacts.SessionPaths:
    '''Create a synthetic completed run folder with valid `RunRecord`.'''
    run = artifacts.SessionPaths.allocate_run(
        sessions_root
    ).init_pipeline_folders()
    cfg = config_override or {
        'session': {'seed': seed, 'device': 'cpu'},
        'models': {'ch': 8},
    }
    identity = session.RunRecord.build_identity(
        config_dict=cfg,
        seed=seed,
        deterministic=True,
        data_identity={
            'prepared_splits_sha256': 'splits_hash_1',
            'prepared_schema_sha256': 'schema_hash_1',
        },
        environment={'device': 'cpu'},
        framework={
            'landseg_version': 'v0.7.0',
            'git_commit': 'abc1234',
            'git_dirty': False,
        },
        started_at='2026-01-01T00:00:00',
    )
    ckpt = run.best_checkpoint('single_epoch')
    ckpt.write_bytes(b'pt-bytes')
    rec = session.RunRecord.start(
        run=run,
        identity=identity,
        selection_metric_name='iou',
    )
    rec.finalize(
        status=status,  # type: ignore[arg-type]
        final_checkpoint=ckpt if status == 'COMPLETED' else None,
        selection_metric_value=val_metric if status == 'COMPLETED' else None,
    )
    return run


def _create_anchor_entry(
    exp_root: pathlib.Path,
    *,
    baseline_epochs: int,
) -> study.BaselineCatalogEntry:
    '''Persist prepared dataset markers and a 3-seed baseline entry.'''
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    prep = art.data_preparation
    prep.root.mkdir(parents=True, exist_ok=True)
    artifacts.Controller[dict](prep.splits_prepared_blocks).persist({
        'train': ['b0'],
        'val': ['b1'],
        'test': ['b2'],
    })
    artifacts.Controller[dict](prep.schema).persist({
        'schema_id': 'dataset_schema/v1',
    })
    base_cfg = configs.RootConfig(command='model-train')
    base_cfg.execution.exp_root = str(exp_root)
    base_cfg.data.preparation.output_dpath = str(prep.root)
    base_cfg.models.model_body = 'unetpp'
    base_cfg.models.set_base_channel(32)
    base_cfg.session.dataloader.batch_size = 24
    base_cfg.session.engine_optim.lr = 5e-4
    base_cfg.session.orchestration.single_phase.num_epochs = baseline_epochs

    seed_evals = []
    for seed, val_score, test_iou in (
        (42, 0.70, 0.65),
        (43, 0.75, 0.68),
        (44, 0.80, 0.71),
    ):
        base_cfg.session.seed = seed
        run = artifacts.SessionPaths.allocate_run(
            art.session.root
        ).init_pipeline_folders()
        ckpt = run.best_checkpoint('single')
        ckpt.write_bytes(b'pt')
        ident = session.RunRecord.build_identity(
            config_dict=base_cfg.as_dict,
            seed=seed,
            deterministic=False,
            preparation_paths=prep,
            environment={'device': 'cpu'},
            framework={
                'landseg_version': 'v0.7.0',
                'git_commit': 'abc',
                'git_dirty': False,
            },
        )
        rec = session.RunRecord.start(
            run=run,
            identity=ident,
            selection_metric_name='iou',
        )
        rec.finalize(
            status='COMPLETED',
            final_checkpoint=ckpt,
            selection_metric_value=val_score,
        )
        seed_evals.append((run, {'iou': test_iou, 'gem': test_iou - 0.05}))

    return study.BaselineCatalog(art.catalog).append(
        entry_id='anchor_v1',
        baseline_name='unetpp_anchor',
        spec_fingerprint='fp_anchor',
        comparison_class='data_baseline',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou', 'gem'],
        seed_evaluations=seed_evals,
    )


def _make_baseline_config(
    tmp_path: pathlib.Path,
    *,
    seeds: list[int],
    allow_dirty: bool = True,
) -> configs.RootConfig:
    '''Build a validated `study-baseline` RootConfig in `tmp_path`.'''
    exp_root = tmp_path / 'exp'
    prep_root = exp_root / 'artifacts' / 'prepared_data'
    prep_root.mkdir(parents=True, exist_ok=True)
    artifacts.Controller[dict](prep_root / 'report.json').persist({
        'status': 'SUCCESS',
    })
    artifacts.Controller[dict](
        prep_root / 'block_splits_prepared.json'
    ).persist({'train': ['b0'], 'val': ['b1'], 'test': ['b2']})
    artifacts.Controller[dict](prep_root / 'schema.json').persist({
        'schema_id': 'dataset_schema/v1',
    })
    cfg = configs.RootConfig(command='study-baseline')
    cfg.execution.exp_root = str(exp_root)
    cfg.data.preparation.output_dpath = str(prep_root)
    cfg.session.output_dpath = str(exp_root / 'sessions')
    cfg.session.orchestration.single_phase.num_epochs = 1
    cfg.study.baseline.name = 'unet_baseline'
    cfg.study.baseline.seeds = seeds
    cfg.study.baseline.selection_metric = 'iou'
    cfg.study.baseline.evaluation_metrics = ['iou', 'gem']
    cfg.study.baseline.representative_policy = 'median_seed'
    cfg.study.baseline.allow_dirty = allow_dirty
    cfg.study.baseline.catalog_dpath = str(exp_root / 'catalog')
    return cfg


def _write_fake_completed_run(
    seed_cfg: configs.RootConfig,
    *,
    val_score: float,
) -> artifacts.SessionPaths:
    '''Persist a synthetic COMPLETED run matching `seed_cfg`.'''
    art = artifacts.ArtifactPaths.from_config(seed_cfg)
    run = artifacts.SessionPaths.allocate_run(
        art.session.root
    ).init_pipeline_folders()
    ckpt = run.checkpoints / 'model_best.pt'
    ckpt.write_bytes(b'fake-checkpoint')
    ident = session.RunRecord.build_identity(
        config_dict=seed_cfg.as_dict,
        seed=seed_cfg.session.seed,
        deterministic=seed_cfg.session.deterministic,
        preparation_paths=art.data_preparation,
        environment={'device': 'cpu'},
        framework={
            'landseg_version': '0.8.0',
            'git_commit': 'abc123',
            'git_dirty': False,
        },
    )
    rec = session.RunRecord.start(
        run=run,
        identity=ident,
        selection_metric_name=seed_cfg.study.baseline.selection_metric,
    )
    rec.finalize(
        status='COMPLETED',
        final_checkpoint=ckpt,
        selection_metric_value=val_score,
    )
    return run


def _persist_anchored_sweep(
    *,
    exp_root: pathlib.Path,
    anchor_entry_id: str,
    catalog_dpath: pathlib.Path,
    db_fpath: pathlib.Path,
) -> None:
    '''Run a synthetic 2-trial anchored sweep and persist `SweepSummary`.'''
    sweep_cfg = configs.RootConfig(command='study-sweep')
    sweep_cfg.execution.exp_root = str(exp_root)
    sweep_cfg.data.preparation.output_dpath = str(
        exp_root / 'artifacts' / 'prepared_data'
    )
    sweep_cfg.session.output_dpath = str(exp_root / 'sweep_runs')
    sweep_cfg.session.orchestration.single_phase.num_epochs = 2
    sweep_cfg.study.sweep.study_name = 'sweep_promo'
    sweep_cfg.study.sweep.storage = f'sqlite:///{db_fpath.as_posix()}'
    sweep_cfg.study.sweep.preset_name = 'base'
    sweep_cfg.study.sweep.n_trials = 2
    sweep_cfg.study.sweep.baseline_entry_id = anchor_entry_id
    sweep_cfg.study.sweep.catalog_dpath = str(catalog_dpath)

    scores = [0.64, 0.79]
    opt_study = study.run_sweep(
        _make_anchored_sweep_builder(
            exp_root / 'sweep_runs',
            scores,
            include_second_epoch=False,
        ),
        sweep_cfg,
    )
    art = artifacts.ArtifactPaths.from_config(sweep_cfg)
    summary = study.build_sweep_summary(
        opt_study,
        sweep_cfg,
        sweeps_root=art.sweeps.root,
    )
    study.persist_sweep_artifacts(summary, opt_study, art.sweeps)


def _make_anchored_sweep_builder(
    session_root: pathlib.Path,
    scores: list[float],
    *,
    include_second_epoch: bool = True,
):
    '''Return a synthetic `runner_builder` yielding scored trial steps.'''
    idx = {'i': 0}

    def builder(_trial_cfg: configs.RootConfig):
        run = artifacts.SessionPaths.allocate_run(
            session_root
        ).init_pipeline_folders()
        best_score = scores[idx['i']]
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
                metric=best_score,
            )
            if include_second_epoch:
                cat.record_save(
                    's',
                    last_fpath=last_pt,
                    epoch=2,
                    best_fpath=None,
                    metric=0.40,
                )
            cat.mark_phase_completed('s')
            cat.persist()
            yield types.SimpleNamespace(
                epoch_in_phase=1,
                val_metrics_value=best_score,
                as_dict={'epoch_in_phase': 1},
            )
            if include_second_epoch:
                yield types.SimpleNamespace(
                    epoch_in_phase=2,
                    val_metrics_value=0.40,
                    as_dict={'epoch_in_phase': 2},
                )

        return run.step_results, runner

    return builder
