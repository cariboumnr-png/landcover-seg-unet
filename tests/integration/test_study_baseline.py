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

# standard imports
import pathlib
import typing
# third-party imports
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.execution as execution
import landseg.session as session
import landseg.study as study


# ----- multi-seed baseline integration tests
def test_study_baseline_e2e_idempotency_and_partial_resume(
    tmp_path: pathlib.Path,
    prepared_dummy_dataset,
    cpu_baseline_config_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: Prepared multi-head dummy dataset and CPU baseline setup.
    When: Executing a 3-seed baseline study, re-running it, and resuming
        after a partial 2-seed run crashes on seed 3.
    Then: Train 3 seeds cleanly, evaluate strictly on `'test'`, persist
        one catalog entry (`n=3` for `iou` and `gem`), reuse on full
        rerun, and reuse colliding completed seeds on resume.
    '''
    prep_root = prepared_dummy_dataset(tmp_path)
    try:
        _verify_e2e_and_idempotent_rerun(
            tmp_path,
            prep_root,
            cpu_baseline_config_factory,
        )
        _verify_partial_seed_resume(
            tmp_path,
            prep_root,
            cpu_baseline_config_factory,
            monkeypatch,
        )
    finally:
        torch.use_deterministic_algorithms(False)


# ----- private helpers
def _verify_e2e_and_idempotent_rerun(
    tmp_path: pathlib.Path,
    prep_root: pathlib.Path,
    cpu_baseline_config_factory,
) -> None:
    '''Verify 3-seed execution, catalog aggregation, and rerun reuse.'''
    exp_root = tmp_path / 'exp_full'
    cfg = cpu_baseline_config_factory(
        exp_root=exp_root,
        prep_root=prep_root,
        baseline_name='dummy_unet_v1',
        seeds=[42, 43, 44],
    )

    entry = execution.execute_command(cfg)
    runs_after_first = artifacts.SessionPaths.list_runs(exp_root / 'sessions')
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

    # verify AC-6 identical rerun reuses catalog entry and creates no new runs
    rerun = execution.execute_command(cfg)
    assert rerun['entry_id'] == entry['entry_id']
    assert (
        artifacts.SessionPaths.list_runs(exp_root / 'sessions')
        == runs_after_first
    )
    assert len(cat.list_entries()) == 1


def _verify_partial_seed_resume(
    tmp_path: pathlib.Path,
    prep_root: pathlib.Path,
    cpu_baseline_config_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    '''Verify colliding COMPLETED seeds are reused after crash on seed 3.'''
    exp_root = tmp_path / 'exp_resume'
    cfg = cpu_baseline_config_factory(
        exp_root=exp_root,
        prep_root=prep_root,
        baseline_name='dummy_resume_v1',
        seeds=[101, 102, 103],
    )

    trained_pass1: list[int] = []
    orig_build = session.build_session_runner

    def _flaky_build_runner(**kwargs: typing.Any) -> typing.Any:
        ctx = kwargs['context']
        seed = int(ctx.seed or 0)
        if kwargs.get('session_type') in ('continuous', 'curriculum'):
            trained_pass1.append(seed)
            if seed == 103:
                raise RuntimeError('injected failure on seed 103')
        return orig_build(**kwargs)

    monkeypatch.setattr(session, 'build_session_runner', _flaky_build_runner)
    with pytest.raises(RuntimeError, match='injected failure on seed 103'):
        execution.execute_command(cfg)
    monkeypatch.undo()

    assert trained_pass1 == [101, 102, 103]
    runs_after_crash = artifacts.SessionPaths.list_runs(exp_root / 'sessions')
    assert len(runs_after_crash) == 5
    first_seed_run_ids = _training_run_ids_by_seed(exp_root, runs_after_crash)
    assert set(first_seed_run_ids) == {101, 102}

    entry = execution.execute_command(cfg)
    runs_after_resume = artifacts.SessionPaths.list_runs(exp_root / 'sessions')
    assert len(runs_after_resume) == 9
    entry_ids_by_seed = {r['seed']: r['run_id'] for r in entry['runs']}
    assert entry_ids_by_seed[101] == first_seed_run_ids[101]
    assert entry_ids_by_seed[102] == first_seed_run_ids[102]
    assert entry_ids_by_seed[103] not in runs_after_crash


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
