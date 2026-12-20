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

'''End-to-end integration tests for anchored sweeps and promotion.'''

# standard imports
import gc
import pathlib
import shutil
import typing
# third-party imports
import mlflow
import torch
# local imports
import landseg.adapters.api as api
import landseg.artifacts as artifacts
import landseg.execution as execution
import landseg.mlops as mlops
import landseg.study as study


# ----- integration tests
def test_anchored_sweep_to_promoted_baseline_and_gated_publication(
    tmp_path: pathlib.Path,
    dummy_data_paths: typing.Any,
):
    '''
    Given: Prepared multi-head dummy dataset on CPU.
    When: Running a 2-seed `study-baseline` (`E0`), anchoring a 2-trial
        1-epoch proxy `study-sweep` onto `E0`, deleting `optuna.db` and
        sweep trial runs, promoting `best_trial` via a 2-seed
        2-epoch `study-baseline` (`E1`), and publishing to MLflow.
    Then: Persist `E0` (`v0.2.0`), record validation-only deltas with
        `schedule_matched=False` in `SweepSummary`, promote `E1` purely
        from `SweepSummary` + `BaselineCatalog` (`AC-5`), record
        `supersedes` and `source_sweep` lineage (`AC-6`), compute
        held-out `test` deltas (`AC-8`), and enforce publication gating
        and governance tags (`AC-9`).
    '''
    prep_root = _prepare_dummy_dataset_via_executor(tmp_path, dummy_data_paths)
    exp_root = tmp_path / 'exp_anchored'
    mlflow_uri = f'sqlite:///{(tmp_path / "mlflow_e2e.db").as_posix()}'

    try:
        e0_id = _run_anchor_baseline(exp_root, prep_root, mlflow_uri)
        summary = _run_anchored_proxy_sweep_and_cleanup(
            exp_root=exp_root,
            prep_root=prep_root,
            anchor_id=e0_id,
        )
        _promote_and_verify_publication(
            exp_root=exp_root,
            prep_root=prep_root,
            anchor_id=e0_id,
            summary=summary,
            mlflow_uri=mlflow_uri,
        )
    finally:
        torch.use_deterministic_algorithms(False)


# ----- private helpers
def _prepare_dummy_dataset_via_executor(
    tmp_path: pathlib.Path,
    dummy_data_paths: typing.Any,
) -> pathlib.Path:
    '''Materialize prepared dataset via `execution.execute_command`.'''
    prep_root = tmp_path / 'prepared_e2e'
    cfg = api.WorldGridConfigurator(experiment_root=tmp_path / 'etl_e2e').cfg
    cfg.execution.verbosity = 'silent'
    cfg.data.update_from_dict({
        'world_grid': {
            'mode': 'ref',
            'output_dpath': str(tmp_path / 'grids_e2e'),
            'ref_fpath': str(dummy_data_paths.extent),
            'tile_size': (256, 256),
            'tile_stride': (128, 128),
        },
        'harmonization': {
            'dataset_manifest': str(dummy_data_paths.manifest),
            'output_dpath': str(tmp_path / 'harm_e2e'),
        },
        'ingestion': {
            'output_dpath': str(tmp_path / 'ingest_e2e'),
            'rebuild': True,
        },
        'preparation': {
            'output_dpath': str(prep_root),
            'rebuild': True,
            'datasetview': {
                'valid_pxs': {'image': 0.05},
                'focal_target': None,
            },
            'partition': {
                'val_ratio': 0.2,
                'test_ratio': 0.1,
                'buffer_step': 1,
            },
            'scoring': {'reward': {0: 1.0}, 'alpha': 1.0, 'beta': 0.5},
            'hydration': {'max_skew_rate': 1.5},
        },
    })
    for cmd in ('world-grid', 'data-harmonize', 'data-ingest', 'data-prepare'):
        cfg.command = cmd
        execution.execute_command(cfg)
    return prep_root


def _run_anchor_baseline(
    exp_root: pathlib.Path,
    prep_root: pathlib.Path,
    mlflow_uri: str,
) -> str:
    '''Execute 2-seed 2-epoch initial baseline `E0` and verify v0.2.0.'''
    builder = (
        api.StudyBaselineConfigurator(
            upstream_dpath=prep_root,
            experiment_root=exp_root,
            deterministic=True,
        )
        .set_baseline(
            'unet_anchor_v1',
            seeds=[42, 43],
            allow_dirty=True,
        )
        .set_model(
            'unet',
            'conv',
            4,
        )
        .set_data_loading(
            8,
            64,
        )
        .set_runtime(
            2,
            None,
            None,
            None,
        )
        .set_device('cpu')
        .set_trackers(
            ['mlflow'],
            tracking_uri=mlflow_uri,
        )
    )
    cfg = builder.running_root_config
    cfg.execution.verbosity = 'silent'
    cfg.session.engine.engine_exec.use_amp = False

    out = execution.execute_command(cfg)
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    entry = study.BaselineCatalog(art.catalog).get(out['entry_id'])
    assert entry.schema_id == 'baseline_catalog_entry/v0.2.0'
    assert isinstance(entry.resolved_config, dict)
    assert entry.supersedes is None
    assert entry.source_sweep is None
    return entry.entry_id


def _run_anchored_proxy_sweep_and_cleanup(
    *,
    exp_root: pathlib.Path,
    prep_root: pathlib.Path,
    anchor_id: str,
) -> study.SweepSummary:
    '''Run 2-trial 1-epoch anchored sweep, verify summary, delete DB/runs.'''
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    optuna_db = exp_root / 'sessions' / 'optuna_e2e.db'
    optuna_uri = f'sqlite:///{optuna_db.as_posix()}'
    runs_before = set(artifacts.SessionPaths.list_runs(art.session.root))

    builder = api.StudySweepConfigurator.from_baseline_entry(
        anchor_id,
        catalog_dpath=art.catalog.root,
        upstream_dpath=prep_root,
        output_dpath=art.session.root,
        optuna_storage=optuna_uri,
        sweeps_dpath=art.sweeps.root,
        seed=7,
        deterministic=True,
    )
    builder.set_sweep(
        study_name='sweep_lr_v1',
        preset_name='base',
        n_trials=2,
        direction='maximize',
    )
    builder.set_base_preset_ranges(
        learning_rate=(1e-4, 1e-3),
        batch_size=(8, 16, 8),
    )
    builder.set_runtime(1, None, None, None)
    assert builder.preflight().status == 'READY'

    sweep_cfg = builder.running_root_config
    sweep_cfg.execution.verbosity = 'silent'
    sweep_cfg.session.engine.engine_exec.use_amp = False
    execution.execute_command(sweep_cfg)

    mlops.sync_optuna_study(
        'sweep_lr_v1',
        exp_root=exp_root,
        sweeps_dpath=art.sweeps.root,
        config=sweep_cfg,
        storage=optuna_uri,
    )
    summary = study.load_sweep_summary(art.sweeps, 'sweep_lr_v1')
    _assert_sweep_summary_invariants(
        summary=summary,
        anchor_id=anchor_id,
        exp_root=exp_root,
        runs_before=runs_before,
    )

    _dispose_and_delete_sweep_scratch(
        optuna_db=optuna_db,
        session_root=art.session.root,
        runs_before=runs_before,
    )
    return summary


def _assert_sweep_summary_invariants(
    *,
    summary: study.SweepSummary,
    anchor_id: str,
    exp_root: pathlib.Path,
    runs_before: set[str],
) -> None:
    '''Assert validation-only sweep deltas and zero test-split leakage.'''
    assert summary.baseline_anchor is not None
    assert summary.baseline_anchor['entry_id'] == anchor_id
    assert summary.baseline_anchor['schedule_matched'] is False
    best = summary.best_trial
    assert best is not None
    assert isinstance(best['delta_vs_baseline_mean'], float)
    assert isinstance(best['delta_vs_baseline_rep'], float)
    assert 'metrics_summary' not in summary.baseline_anchor
    assert 'test' not in str(summary.baseline_anchor).lower()
    assert all('test' not in str(t).lower() for t in summary.ranked_trials)

    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    new_runs = set(artifacts.SessionPaths.list_runs(art.session.root)) - (
        runs_before
    )
    assert new_runs
    for run_id in new_runs:
        run_paths = artifacts.resolve_session_run(exp_root, run_id=run_id)
        run_cfg = artifacts.Controller[dict](run_paths.config).fetch()
        assert run_cfg is not None
        assert run_cfg.get('command') != 'model-evaluate'
        assert not run_paths.evaluation.exists()


def _dispose_and_delete_sweep_scratch(
    *,
    optuna_db: pathlib.Path,
    session_root: pathlib.Path,
    runs_before: set[str],
) -> None:
    '''Delete `optuna.db` and sweep trial folders to enforce AC-5.'''
    gc.collect()
    for obj in gc.get_objects():
        cls = type(obj)
        if cls.__name__ == 'Engine' and 'sqlalchemy' in cls.__module__:
            if optuna_db.name in str(obj.url):
                obj.dispose()
    optuna_db.unlink()
    assert not optuna_db.exists()

    for run_id in set(artifacts.SessionPaths.list_runs(session_root)) - (
        runs_before
    ):
        shutil.rmtree(session_root / run_id)


def _promote_and_verify_publication(
    *,
    exp_root: pathlib.Path,
    prep_root: pathlib.Path,
    anchor_id: str,
    summary: study.SweepSummary,
    mlflow_uri: str,
) -> None:
    '''Promote best trial into 2-seed baseline `E1` and publish to MLflow.'''
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    builder = api.StudyBaselineConfigurator(
        experiment_root=exp_root,
        upstream_dpath=prep_root,
        catalog_dpath=art.catalog.root,
        sweeps_dpath=art.sweeps.root,
        deterministic=True,
    )
    builder.set_baseline(
        'unet_promoted_v1',
        seeds=[42, 43],
        comparison_class='tuning_experiment',
        allow_dirty=True,
    )
    builder.set_sweep_source('sweep_lr_v1', sweeps_dpath=art.sweeps.root)
    # Intentionally set conflicting body to prove promotion restores anchor
    builder.set_model('unetpp', 'conv', 4)
    builder.set_runtime(2, None, None, None)
    builder.set_device('cpu')
    builder.set_trackers(['mlflow'], tracking_uri=mlflow_uri)
    assert builder.preflight().status == 'READY'

    promo_cfg = builder.running_root_config
    promo_cfg.execution.verbosity = 'silent'
    promo_cfg.session.engine.engine_exec.use_amp = False
    e1_out = execution.execute_command(promo_cfg)

    cat_mgr = study.BaselineCatalog(art.catalog)
    e0 = cat_mgr.get(anchor_id)
    e1 = cat_mgr.get(e1_out['entry_id'])
    _assert_promoted_entry_and_publish(
        exp_root=exp_root,
        e0=e0,
        e1=e1,
        summary=summary,
        mlflow_uri=mlflow_uri,
    )


def _assert_promoted_entry_and_publish(
    *,
    exp_root: pathlib.Path,
    e0: study.BaselineCatalogEntry,
    e1: study.BaselineCatalogEntry,
    summary: study.SweepSummary,
    mlflow_uri: str,
) -> None:
    '''Verify promoted entry lineage, held-out comparison, and registry.'''
    best = summary.best_trial
    assert best is not None
    assert e1.supersedes == e0.entry_id
    assert e1.comparison_class == 'tuning_experiment'
    assert isinstance(e1.source_sweep, dict)
    assert e1.source_sweep['study_name'] == 'sweep_lr_v1'
    assert e1.source_sweep['trial_number'] == best['trial_number']
    assert isinstance(e1.resolved_config, dict)
    assert e1.resolved_config['models']['model_body'] == 'unet'
    phases = (
        e1.resolved_config['session']['orchestration']['curriculum']['single'][
            'phases'
        ]
    )
    assert phases[0]['num_epochs'] == 2

    comparison = study.compare_entries(e1, e0)
    assert comparison['data_identity'] == e0.data_identity
    assert set(comparison['metrics']) == {'iou', 'gem'}
    assert isinstance(comparison['metrics']['iou']['mean_delta'], float)
    improved = bool(comparison['metrics']['iou']['improved'])

    if not improved:
        gated = mlops.register_unity_catalog_model(
            exp_root=exp_root,
            entry_id=e1.entry_id,
            tracking_uri=mlflow_uri,
            require_improvement=True,
        )
        assert gated == 'SKIPPED_NO_IMPROVEMENT'

    mv = mlops.register_unity_catalog_model(
        exp_root=exp_root,
        entry_id=e1.entry_id,
        tracking_uri=mlflow_uri,
        require_improvement=improved,
    )
    client = mlflow.MlflowClient(
        tracking_uri=mlflow_uri,
        registry_uri=mlflow_uri,
    )
    fetched = client.get_model_version(mv.name, mv.version)
    assert fetched.tags['entry_id'] == e1.entry_id
    assert fetched.tags['supersedes_entry_id'] == e0.entry_id
    assert fetched.tags['source_sweep_study'] == 'sweep_lr_v1'
    assert fetched.tags['source_sweep_preset'] == 'base'
    assert fetched.tags['source_trial_number'] == str(best['trial_number'])
    assert fetched.tags['comparison_class'] == 'tuning_experiment'
