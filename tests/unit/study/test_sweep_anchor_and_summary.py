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

'''Unit tests for baseline-anchored sweeps, SweepSummary, and replay.'''

# standard imports
import pathlib
import types
# third-party imports
import optuna
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.session as session
import landseg.study as study


# ----- `resolve_sweep_anchor` tests
def test_resolve_sweep_anchor_hydrates_controlled_sections_and_keeps_schedule(
    tmp_path,
):
    '''
    Given: A persisted baseline catalog entry (`unetpp`, `base_ch=32`,
        `num_epochs=10`, `rep_seed=43`) and a sweep config with a 3-epoch
        proxy trial schedule.
    When: Calling `study.resolve_sweep_anchor` with `inherit_baseline=True`.
    Then: Hydrate `models`, `dataloader`, `engine`, `selection_metric`,
        `direction`, and `session.seed=43` while keeping `num_epochs=3`
        and flagging `schedule_matched=False` (AC-2, AC-4).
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
    assert hydrated.session.dataloader.batch_size == 24
    assert hydrated.session.engine_optim.lr == pytest.approx(5e-4)
    assert hydrated.session.seed == 43
    assert hydrated.session.orchestration.single_phase.num_epochs == 3
    assert anchor.schedule_matched is False
    assert anchor.val_summary['representative_seed'] == 43
    assert 'gem' not in anchor.as_dict['val_summary']

    # Matching epoch schedule flips `schedule_matched` to True
    sweep_cfg.session.orchestration.single_phase.num_epochs = 10
    _, matched_anchor = study.resolve_sweep_anchor(sweep_cfg)
    assert matched_anchor is not None and matched_anchor.schedule_matched


def test_resolve_sweep_anchor_rejects_data_and_metric_mismatches(tmp_path):
    '''
    Given: A baseline catalog entry and sweep configs with altered
        prepared splits, mismatched metric, or conflicting direction.
    When: Calling `study.resolve_sweep_anchor`.
    Then: Raise `ArtifactError` before any trials execute (AC-3).
    '''
    exp_root = tmp_path / 'exp'
    entry = _create_anchor_entry(exp_root, baseline_epochs=5)

    # Metric mismatch when `inherit_baseline=False`
    bad_metric = configs.RootConfig(command='study-sweep')
    bad_metric.execution.exp_root = str(exp_root)
    bad_metric.study.sweep.baseline_entry_id = entry.entry_id
    bad_metric.study.sweep.inherit_baseline = False
    bad_metric.study.sweep.selection_metric = 'gem'
    with pytest.raises(artifacts.ArtifactError, match='selection_metric'):
        study.resolve_sweep_anchor(bad_metric)

    # Direction mismatch when `inherit_baseline=False`
    bad_dir = configs.RootConfig(command='study-sweep')
    bad_dir.execution.exp_root = str(exp_root)
    bad_dir.study.sweep.baseline_entry_id = entry.entry_id
    bad_dir.study.sweep.inherit_baseline = False
    bad_dir.study.sweep.direction = 'minimize'
    with pytest.raises(artifacts.ArtifactError, match='direction'):
        study.resolve_sweep_anchor(bad_dir)

    # Prepared dataset splits mutated after baseline was established
    prep_paths = artifacts.ArtifactPaths.from_exp_root(
        exp_root
    ).data_preparation
    artifacts.Controller[dict](prep_paths.splits_prepared_blocks).persist({
        'train': ['mutated_block'],
    })
    mutated_data = configs.RootConfig(command='study-sweep')
    mutated_data.execution.exp_root = str(exp_root)
    mutated_data.study.sweep.baseline_entry_id = entry.entry_id
    with pytest.raises(artifacts.ArtifactError, match='data_identity'):
        study.resolve_sweep_anchor(mutated_data)


# ----- `apply_trial_params` replay tests
def test_apply_trial_params_replays_presets_and_rejects_bad_inputs():
    '''
    Given: Base `RootConfig` dicts and sampled trial params for `'quick'`
        and conditional `'capacity'` presets.
    When: Calling `study.apply_trial_params`.
    Then: Reconstruct exact mutated configurations or raise
        `ArtifactError` on unknown presets / missing params (AC-5).
    '''
    base_cfg = configs.RootConfig(command='study-sweep')
    base_cfg.study.sweep.selection_metric = 'gem'
    base_cfg.study.sweep.direction = 'minimize'

    replayed_quick = study.apply_trial_params(
        base_cfg.as_dict,
        'quick',
        {
            'optimizer.lr': 2e-3,
            'optimizer.weight_decay': 1e-4,
            'data.batch_size': 32,
            'runtime.use_amp': False,
        },
    )
    assert replayed_quick.session.engine_optim.lr == pytest.approx(2e-3)
    assert replayed_quick.session.engine_optim.weight_decay == pytest.approx(
        1e-4
    )
    assert replayed_quick.session.dataloader.batch_size == 32
    assert replayed_quick.session.engine_exec.use_amp is False
    assert replayed_quick.session.orchestration.monitor.metric_name == 'gem'
    assert replayed_quick.session.orchestration.monitor.track_mode == 'min'

    replayed_cap = study.apply_trial_params(
        base_cfg,
        'capacity',
        {
            'model.model_body': 'unetppp',
            'model.base_channel': 48,
            'model.bottleneck': 'transformer',
            'bottleneck.num_transformer_blocks': 2,
            'transformer.num_heads': 4,
            'transformer.mlp_ratio': 2.5,
            'transformer.dropout': 0.1,
            'transformer.attn_dropout': 0.2,
        },
    )
    assert replayed_cap.models.model_body == 'unetppp'
    assert replayed_cap.models.unet_backbone_config.body.base_ch == 48
    assert replayed_cap.models.bottleneck == 'transformer'
    bneck = replayed_cap.models.unet_backbone_config.bottleneck
    assert bneck.num_transformer_blocks == 2
    assert bneck.transformer_params.num_heads == 4

    with pytest.raises(artifacts.ArtifactError, match='Unknown sweep preset'):
        study.apply_trial_params(base_cfg, 'unknown_preset', {})

    with pytest.raises(artifacts.ArtifactError, match='Failed to replay'):
        study.apply_trial_params(base_cfg, 'base', {'optim.lr': 1e-3})


# ----- `run_sweep`, `SweepSummary`, and direction ranking tests
def test_anchored_run_sweep_and_sweep_summary_round_trip(tmp_path):
    '''
    Given: An anchor baseline entry (`mean_val=0.75`, `rep_val=0.75`) and
        a 2-trial anchored sweep.
    When: Executing `study.run_sweep`, `build_sweep_summary`,
        `persist_sweep_artifacts`, and `load_sweep_summary`.
    Then: Persist `sweep_summary/v0.1.0` with relocatable `run_folder`s,
        validation-only deltas, and exact round-trip fidelity (AC-4,
        AC-6).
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
    call_idx = {'i': 0}

    def fake_builder(trial_cfg: configs.RootConfig):
        assert trial_cfg.models.model_body == 'unetpp'
        assert trial_cfg.session.seed == 43
        run = artifacts.SessionPaths.allocate_run(
            art.session.root
        ).init_pipeline_folders()
        score = scores[call_idx['i']]
        call_idx['i'] += 1

        def runner():
            last_pt = run.last_checkpoint('single_epoch')
            last_pt.write_bytes(b'last')
            ckpt = run.best_checkpoint('single_epoch')
            ckpt.write_bytes(b'pt')
            cat = session.CheckpointCatalog(run=run)
            cat.record_save(
                'single',
                last_fpath=last_pt,
                epoch=1,
                best_fpath=ckpt,
                metric=score,
            )
            cat.mark_phase_completed('single')
            cat.persist()
            step_state = types.SimpleNamespace(
                epoch_in_phase=1,
                val_metrics_value=score,
                as_dict={'epoch_in_phase': 1},
            )
            yield step_state

        return run.step_results, runner

    opt_study = study.run_sweep(fake_builder, sweep_cfg)
    assert opt_study.user_attrs['baseline_entry_id'] == entry.entry_id
    assert opt_study.user_attrs['schedule_matched'] is False

    summary = study.build_sweep_summary(
        opt_study,
        sweep_cfg,
        sweeps_root=art.sweeps.root,
    )
    paths_written = study.persist_sweep_artifacts(
        summary,
        opt_study,
        art.sweeps,
    )
    assert paths_written['summary'] == art.sweeps.summary('anchored_s1')
    assert paths_written['trials_table'] == art.sweeps.trials_table(
        'anchored_s1'
    )
    assert paths_written['trials_table'] is not None
    assert paths_written['trials_table'].is_file()

    loaded = study.load_sweep_summary(art.sweeps, 'anchored_s1')
    assert loaded.as_dict == summary.as_dict
    assert loaded.best_trial is not None
    assert loaded.best_trial['value'] == pytest.approx(0.83)
    assert loaded.best_trial['delta_vs_baseline_mean'] == pytest.approx(0.08)
    assert loaded.best_trial['delta_vs_baseline_rep'] == pytest.approx(0.08)
    assert str(loaded.best_trial['run_folder']).startswith('../../results/')
    assert loaded.baseline_anchor is not None
    assert 'metrics_summary' not in loaded.baseline_anchor


def test_rank_trials_infers_minimize_and_maximize_directions(tmp_path):
    '''
    Given: Persisted `minimize` and `maximize` Optuna studies.
    When: Calling `study.rank_trials` without an explicit `ascending`
        argument.
    Then: Rank lowest value first for `minimize` and highest value first
        for `maximize` (AC-6).
    '''
    storage_uri = f"sqlite:///{(tmp_path / 'rank.db').as_posix()}"

    min_study = optuna.create_study(
        study_name='min_s',
        storage=storage_uri,
        direction='minimize',
    )
    min_study.optimize(lambda t: [0.40, 0.12, 0.25][t.number], n_trials=3)
    ranked_min = study.rank_trials('min_s', storage_uri)
    assert [r['value'] for r in ranked_min] == [0.12, 0.25, 0.40]

    max_study = optuna.create_study(
        study_name='max_s',
        storage=storage_uri,
        direction='maximize',
    )
    max_study.optimize(lambda t: [0.40, 0.88, 0.25][t.number], n_trials=3)
    ranked_max = study.rank_trials('max_s', storage_uri)
    assert [r['value'] for r in ranked_max] == [0.88, 0.40, 0.25]


# ----- private helpers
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
