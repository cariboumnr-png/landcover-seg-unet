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

'''Integration tests for reproducible baselines (AC-5 and AC-6).'''

# pylint: disable=protected-access

# standard imports
import pathlib
import typing
# third-party imports
import pytest
import torch
# local imports
import landseg.adapters.api as api
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.pipelines as pipelines
import landseg.execution.workflows.batch_ingest as batch_ingest
import landseg.execution.workflows.study_baseline as study_baseline
import landseg.study as study


# ----- AC-5 & AC-6 multi-seed CPU integration test
def test_baseline_study_e2e_idempotency_and_partial_resume(
    tmp_path: pathlib.Path,
    dummy_data_paths: typing.Any,
):
    '''
    Given: Prepared multi-head dummy dataset and CPU baseline setup.
    When: Executing a 3-seed baseline study, re-running it, and resuming
        after a partial 2-seed run crashes on seed 3.
    Then: Train 3 seeds cleanly, evaluate strictly on `'test'`, persist
        one catalog entry (`n=3` for `iou` and `gem`), reuse on full
        rerun, and reuse colliding completed seeds on resume.
    '''
    prep_root = _prepare_dummy_dataset(tmp_path, dummy_data_paths)
    try:
        _verify_e2e_and_idempotent_rerun(tmp_path, prep_root)
        _verify_partial_seed_resume(tmp_path, prep_root)
    finally:
        torch.use_deterministic_algorithms(False)


# ----- scenario verifiers
def _verify_e2e_and_idempotent_rerun(
    tmp_path: pathlib.Path,
    prep_root: pathlib.Path,
) -> None:
    '''Verify 3-seed execution, catalog aggregation, and rerun reuse.'''
    exp_root = tmp_path / 'exp_full'
    cfg = _build_cpu_baseline_config(
        exp_root=exp_root,
        prep_root=prep_root,
        baseline_name='dummy_unet_v1',
        seeds=[42, 43, 44],
    )

    entry = study_baseline.execute_study_baseline(cfg)
    runs_after_first = artifacts.SessionPaths.list_runs(exp_root / 'results')
    assert len(runs_after_first) == 6
    assert entry['baseline_name'] == 'dummy_unet_v1'
    assert [r['seed'] for r in entry['runs']] == [42, 43, 44]
    assert entry['metrics_summary']['iou']['n'] == 3
    assert entry['metrics_summary']['gem']['n'] == 3

    cat_paths = artifacts.ArtifactPaths.from_config(cfg).catalog
    cat = study.BaselineCatalog(cat_paths)
    entries = cat.list_entries()
    assert len(entries) == 1
    assert entries[0].entry_id == entry['entry_id']

    for run_id in runs_after_first:
        run_paths = artifacts.resolve_session_run(exp_root, run_id=run_id)
        run_cfg = artifacts.Controller[dict](run_paths.config).fetch()
        if run_cfg and run_cfg.get('command') == 'model-evaluate':
            assert run_cfg['session']['evaluation']['split'] == 'test'
            ev = artifacts.Controller[dict](run_paths.evaluation).fetch()
            assert ev is not None
            assert 'iou' in ev['target_metrics']
            assert 'gem' in ev['target_metrics']

    # AC-6: Identical rerun reuses catalog entry and allocates no new runs.
    rerun = study_baseline.execute_study_baseline(cfg)
    assert rerun['entry_id'] == entry['entry_id']
    assert (
        artifacts.SessionPaths.list_runs(exp_root / 'results')
        == runs_after_first
    )
    assert len(cat.list_entries()) == 1


def _verify_partial_seed_resume(
    tmp_path: pathlib.Path,
    prep_root: pathlib.Path,
) -> None:
    '''Verify colliding COMPLETED seeds are reused after crash on seed 3.'''
    exp_root = tmp_path / 'exp_resume'
    cfg = _build_cpu_baseline_config(
        exp_root=exp_root,
        prep_root=prep_root,
        baseline_name='dummy_resume_v1',
        seeds=[101, 102, 103],
    )

    trained_pass1: list[int] = []

    def flaky_runner(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
        seed = int(seed_cfg.session.seed or 0)
        trained_pass1.append(seed)
        if seed == 103:
            raise RuntimeError('injected failure on seed 103')
        return study_baseline._run_seed_training(seed_cfg)

    with pytest.raises(RuntimeError, match='injected failure on seed 103'):
        study.run_baseline(
            cfg,
            flaky_runner,
            study_baseline._evaluate_test_checkpoint,
        )

    assert trained_pass1 == [101, 102, 103]
    runs_after_crash = artifacts.SessionPaths.list_runs(exp_root / 'results')
    assert len(runs_after_crash) == 4
    first_seed_run_ids = _training_run_ids_by_seed(exp_root, runs_after_crash)
    assert set(first_seed_run_ids) == {101, 102}

    entry = study_baseline.execute_study_baseline(cfg)
    runs_after_resume = artifacts.SessionPaths.list_runs(exp_root / 'results')
    assert len(runs_after_resume) == 8
    entry_ids_by_seed = {r['seed']: r['run_id'] for r in entry['runs']}
    assert entry_ids_by_seed[101] == first_seed_run_ids[101]
    assert entry_ids_by_seed[102] == first_seed_run_ids[102]
    assert entry_ids_by_seed[103] not in runs_after_crash


# ----- internal helpers
def _prepare_dummy_dataset(
    tmp_path: pathlib.Path,
    dummy_data_paths: typing.Any,
) -> pathlib.Path:
    '''Run ETL pipeline stages once to produce prepared dummy data.'''
    schema = api.WorldGridConfigurator(experiment_root=tmp_path / 'etl').cfg
    schema.execution.verbosity = 'silent'

    grid_cfg = schema.data.world_grid
    grid_cfg.mode = 'ref'
    grid_cfg.output_dpath = str(tmp_path / 'world_grids')
    grid_cfg.ref_fpath = dummy_data_paths.extent
    grid_cfg.tile_size = (256, 256)
    grid_cfg.tile_stride = (128, 128)

    harm_cfg = schema.data.harmonization
    harm_cfg.dataset_manifest = dummy_data_paths.manifest
    harm_cfg.output_dpath = str(tmp_path / 'harmonized')

    ingest_cfg = schema.data.ingestion
    ingest_cfg.output_dpath = str(tmp_path / 'ingested_data')
    ingest_cfg.rebuild = True

    prep_root = tmp_path / 'prepared_data'
    prep_cfg = schema.data.preparation
    prep_cfg.output_dpath = str(prep_root)
    prep_cfg.rebuild = True
    prep_cfg.datasetview.valid_pxs = {'image': 0.05}
    prep_cfg.datasetview.focal_target = None
    prep_cfg.partition.val_ratio = 0.2
    prep_cfg.partition.test_ratio = 0.1
    prep_cfg.partition.buffer_step = 1
    prep_cfg.scoring.reward = {0: 1.0}
    prep_cfg.scoring.alpha = 1.0
    prep_cfg.scoring.beta = 0.5
    prep_cfg.hydration.max_skew_rate = 1.5

    pipelines.WorldGridGeneration(schema).run()
    pipelines.DataHarmonization(schema).run()
    batch_ingest.execute_batch_ingest(schema)
    pipelines.DataPreparation(schema).run()
    return prep_root


def _build_cpu_baseline_config(
    *,
    exp_root: pathlib.Path,
    prep_root: pathlib.Path,
    baseline_name: str,
    seeds: list[int],
) -> configs.RootConfig:
    '''Build a fast CPU `study-baseline` RootConfig via public API.'''
    builder = api.StudyBaselineConfigurator(
        experiment_root=exp_root,
        upstream_dpath=prep_root,
        deterministic=True,
    )
    builder.set_baseline(
        baseline_name,
        seeds=seeds,
        comparison_class='data_baseline',
        allow_dirty=True,
    )
    builder.set_model(body='unet', bottleneck='conv', base_channel=4)
    builder.set_data_loading(batch_size=2, patch_size=16)
    builder.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    builder.set_device('cpu')

    root = builder.running_root_config
    root.execution.verbosity = 'silent'
    root.session.engine.engine_exec.use_amp = False
    return root


def _training_run_ids_by_seed(
    exp_root: pathlib.Path,
    run_ids: list[str],
) -> dict[int, str]:
    '''Map seed -> training run_id for completed training folders.'''
    mapping: dict[int, str] = {}
    for run_id in run_ids:
        run_paths = artifacts.resolve_session_run(exp_root, run_id=run_id)
        if not run_paths.run_record.is_file():
            continue
        rec = artifacts.Controller[dict](run_paths.run_record).fetch()
        if rec and rec.get('status') == 'COMPLETED':
            seed = rec['identity']['seed']
            mapping[int(seed)] = run_id
    return mapping
