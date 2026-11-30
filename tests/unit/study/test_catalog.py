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

'''Unit tests for `landseg.study.catalog` invariants and aggregation.'''

# standard imports
import pathlib
import statistics
# third-party imports
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.session as session
import landseg.study as study
import landseg.study.catalog as catalog_mod


# ----- `BaselineCatalog` tests
def test_catalog_append_aggregates_metrics_and_rebuilds_index(tmp_path):
    '''
    Given: Three completed seed runs and test-split evaluation metrics.
    When: Appending a catalog entry and reading via `get`, `list`, and
        `index.json`.
    Then: Compute exact mean and sample std dev, pick median seed, and
        write relocatable paths into `entry` and `index.json` (AC-5).
    '''
    exp_root = tmp_path / 'exp'
    cat_paths = artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    catalog = study.BaselineCatalog(cat_paths)

    r42 = _make_completed_run(exp_root / 'results', seed=42, val_metric=0.72)
    r43 = _make_completed_run(exp_root / 'results', seed=43, val_metric=0.80)
    r44 = _make_completed_run(exp_root / 'results', seed=44, val_metric=0.86)

    evals = [
        (r42, {'iou': 0.70, 'gem': 0.60}),
        (r43, {'iou': 0.80, 'gem': 0.75}),
        (r44, {'iou': 0.90, 'gem': 0.85}),
    ]
    entry = catalog.append(
        entry_id='base_v1',
        baseline_name='unet_base',
        spec_fingerprint='spec_fp_1',
        comparison_class='data_baseline',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou', 'gem'],
        seed_evaluations=evals,
        created_at='2026-01-01T01:00:00',
    )

    assert isinstance(entry, study.BaselineCatalogEntry)
    assert entry.schema_id == 'baseline_catalog_entry/v0.2.0'
    assert entry.resolved_config == {
        'models': {'ch': 8},
        'session': {'device': 'cpu'},
    }
    assert entry.source_sweep is None
    assert entry.representative_run['seed'] == 43
    assert entry.representative_run['run_id'] == 'run_0002'
    assert entry.representative_run['run_folder'] == '../../results/run_0002'
    assert entry.representative_run['checkpoint'] == (
        'checkpoints/single_epoch_best.pt'
    )
    assert entry.representative_run['duration_sec'] == pytest.approx(12.5)
    assert all(r['duration_sec'] == pytest.approx(12.5) for r in entry.runs)

    assert entry.metrics_summary['iou']['n'] == 3
    assert entry.metrics_summary['iou']['mean'] == pytest.approx(0.80)
    assert entry.metrics_summary['iou']['std'] == pytest.approx(
        statistics.stdev([0.70, 0.80, 0.90])
    )
    assert entry.metrics_summary['gem']['mean'] == pytest.approx(
        statistics.fmean([0.60, 0.75, 0.85])
    )

    loaded = catalog.get('base_v1')
    assert loaded.as_dict == entry.as_dict
    assert cat_paths.index.is_file()
    index_payload = artifacts.Controller[dict](cat_paths.index).fetch()
    assert index_payload['schema_id'] == 'baseline_catalog_index/v0.1.0'
    assert index_payload['count'] == 1
    assert index_payload['records'][0]['entry_id'] == 'base_v1'

    match = catalog.find_matching_entry(
        spec_fingerprint='spec_fp_1',
        data_identity=entry.data_identity,
        framework_version='v0.7.0',
    )
    assert match is not None and match.entry_id == 'base_v1'


def test_catalog_rejects_mismatched_group_and_overwrites(tmp_path):
    '''
    Given: Runs with mismatched seedless config, mismatched data
        identity, non-COMPLETED status, missing supersedes, or duplicate
        entry IDs.
    When: Calling `BaselineCatalog.append(...)`.
    Then: Reject each invariant violation with `ArtifactError` (AC-7).
    '''
    exp_root = tmp_path / 'exp'
    results_root = exp_root / 'results'
    cat_paths = artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    catalog = study.BaselineCatalog(cat_paths)

    r1 = _make_completed_run(results_root, seed=42, val_metric=0.75)
    r_diff_cfg = _make_completed_run(
        results_root,
        seed=43,
        val_metric=0.76,
        config_override={'session': {'seed': 43}, 'models': {'ch': 16}},
    )
    with pytest.raises(artifacts.ArtifactError, match='config_fingerprint'):
        catalog.append(
            entry_id='bad_cfg',
            baseline_name='b',
            spec_fingerprint='s',
            comparison_class='data_baseline',
            representative_policy='median_seed',
            selection_metric='iou',
            evaluation_metrics=['iou'],
            seed_evaluations=[(r1, {'iou': 0.7}), (r_diff_cfg, {'iou': 0.8})],
        )

    r_diff_data = _make_completed_run(
        results_root,
        seed=44,
        val_metric=0.77,
        data_identity={
            'prepared_splits_sha256': 'different_splits',
            'prepared_schema_sha256': 'schema_hash_1',
        },
    )
    with pytest.raises(artifacts.ArtifactError, match='data_identity'):
        catalog.append(
            entry_id='bad_data',
            baseline_name='b',
            spec_fingerprint='s',
            comparison_class='data_baseline',
            representative_policy='median_seed',
            selection_metric='iou',
            evaluation_metrics=['iou'],
            seed_evaluations=[(r1, {'iou': 0.7}), (r_diff_data, {'iou': 0.8})],
        )

    r_failed = _make_completed_run(
        results_root,
        seed=45,
        val_metric=0.50,
        status='FAILED',
    )
    with pytest.raises(artifacts.ArtifactError, match='COMPLETED'):
        catalog.append(
            entry_id='bad_status',
            baseline_name='b',
            spec_fingerprint='s',
            comparison_class='data_baseline',
            representative_policy='median_seed',
            selection_metric='iou',
            evaluation_metrics=['iou'],
            seed_evaluations=[(r_failed, {'iou': 0.5})],
        )

    with pytest.raises(artifacts.ArtifactError, match='not found'):
        catalog.append(
            entry_id='bad_supersedes',
            baseline_name='b',
            spec_fingerprint='s',
            comparison_class='framework_regression',
            representative_policy='median_seed',
            selection_metric='iou',
            evaluation_metrics=['iou'],
            seed_evaluations=[(r1, {'iou': 0.7})],
            supersedes='nonexistent_entry',
        )

    catalog.append(
        entry_id='immutable_entry',
        baseline_name='b',
        spec_fingerprint='s',
        comparison_class='data_baseline',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(r1, {'iou': 0.7})],
    )
    with pytest.raises(artifacts.ArtifactError, match='append-only'):
        catalog.append(
            entry_id='immutable_entry',
            baseline_name='b',
            spec_fingerprint='s',
            comparison_class='data_baseline',
            representative_policy='median_seed',
            selection_metric='iou',
            evaluation_metrics=['iou'],
            seed_evaluations=[(r1, {'iou': 0.7})],
        )


def test_representative_selection_is_isolated_from_test_metrics(
    tmp_path,
    monkeypatch,
):
    '''
    Given: Validation-only candidates and completed runs with inverted
        test-split evaluation scores.
    When: Selecting representative seed via `select_representative` and
        via `BaselineCatalog.append`.
    Then: Selection receives only `SelectionCandidate` objects without
        test metrics and chooses identically regardless of test scores
        (AC-8).
    '''
    captured_candidates: list[list[catalog_mod.SelectionCandidate]] = []
    real_selector = catalog_mod.select_representative

    def _spy_selector(candidates, policy):
        captured_candidates.append(list(candidates))
        return real_selector(candidates, policy)

    monkeypatch.setattr(
        'landseg.study.catalog.catalog.select_representative',
        _spy_selector,
    )

    exp_root = tmp_path / 'exp'
    cat = study.BaselineCatalog(
        artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    )
    r42 = _make_completed_run(exp_root / 'results', seed=42, val_metric=0.70)
    r43 = _make_completed_run(exp_root / 'results', seed=43, val_metric=0.80)
    r44 = _make_completed_run(exp_root / 'results', seed=44, val_metric=0.90)

    # Validation picks seed 43 for median_seed, even though test scores favor 42
    entry_a = cat.append(
        entry_id='entry_a',
        baseline_name='iso',
        spec_fingerprint='sp',
        comparison_class='data_baseline',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[
            (r42, {'iou': 0.99}),
            (r43, {'iou': 0.50}),
            (r44, {'iou': 0.51}),
        ],
    )
    entry_b = cat.append(
        entry_id='entry_b',
        baseline_name='iso',
        spec_fingerprint='sp',
        comparison_class='data_baseline',
        representative_policy='best_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[
            (r42, {'iou': 0.99}),
            (r43, {'iou': 0.50}),
            (r44, {'iou': 0.51}),
        ],
    )

    assert entry_a.representative_run['seed'] == 43
    assert entry_b.representative_run['seed'] == 44
    assert len(captured_candidates) == 2
    for batch in captured_candidates:
        assert all(isinstance(c, catalog_mod.SelectionCandidate) for c in batch)
        assert all(
            not hasattr(c, 'evaluation_metrics') for c in batch
        )

    min_picked = real_selector(
        [
            catalog_mod.SelectionCandidate(42, 'r1', 0.45, track_mode='min'),
            catalog_mod.SelectionCandidate(43, 'r2', 0.18, track_mode='min'),
            catalog_mod.SelectionCandidate(44, 'r3', 0.31, track_mode='min'),
        ],
        'best_seed',
    )
    assert min_picked.seed == 43


def test_catalog_legacy_v0_1_0_compat_and_config_resolution(tmp_path):
    '''
    Given: A persisted v0.1.0 catalog entry without `resolved_config`
        and a v0.2.0 entry with `resolved_config` and `source_sweep`.
    When: Loading entries via `BaselineCatalog.get` and resolving base
        configurations via `resolve_entry_config`.
    Then: Accept both schema versions and fall back to representative
        `RunRecord` on v0.1.0 entries (AC-7).
    '''
    exp_root = tmp_path / 'exp'
    cat_paths = artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    cat = study.BaselineCatalog(cat_paths)

    r42 = _make_completed_run(exp_root / 'results', seed=42, val_metric=0.68)
    v2_entry = cat.append(
        entry_id='promoted_v2',
        baseline_name='unet_tuned',
        spec_fingerprint='fp_v2',
        comparison_class='tuning_experiment',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(r42, {'iou': 0.71})],
        source_sweep={'study_name': 's1', 'trial_number': 3},
    )
    assert cat.resolve_entry_config(v2_entry) == {
        'models': {'ch': 8},
        'session': {'device': 'cpu'},
    }
    assert v2_entry.source_sweep == {'study_name': 's1', 'trial_number': 3}

    # Persist synthetic v0.1.0 payload lacking `resolved_config`/`source_sweep`
    legacy_payload = v2_entry.as_dict
    legacy_payload['schema_id'] = 'baseline_catalog_entry/v0.1.0'
    legacy_payload['entry_id'] = 'legacy_v1'
    legacy_payload.pop('resolved_config', None)
    legacy_payload.pop('source_sweep', None)
    legacy_fp = cat_paths.entry_fpath('legacy_v1')
    artifacts.Controller[dict](
        legacy_fp,
        schema_id='baseline_catalog_entry/v0.1.0',
    ).persist(legacy_payload)

    loaded_legacy = cat.get('legacy_v1')
    assert loaded_legacy.schema_id == 'baseline_catalog_entry/v0.1.0'
    assert loaded_legacy.resolved_config is None
    assert loaded_legacy.source_sweep is None
    assert cat.resolve_entry_config(loaded_legacy) == {
        'models': {'ch': 8},
        'session': {'device': 'cpu'},
    }


def test_summarize_validation_and_compare_entries(tmp_path):
    '''
    Given: Reference and candidate catalog entries on matching vs
        mismatched datasets.
    When: Calling `summarize_entry_validation` and `compare_entries`.
    Then: Summarize validation stats without test metrics (AC-4) and
        compute directional held-out test deltas and errors (AC-6).
    '''
    exp_root = tmp_path / 'exp'
    cat = study.BaselineCatalog(
        artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    )
    b42 = _make_completed_run(exp_root / 'results', seed=42, val_metric=0.60)
    b43 = _make_completed_run(exp_root / 'results', seed=43, val_metric=0.70)
    ref_entry = cat.append(
        entry_id='ref_01',
        baseline_name='base',
        spec_fingerprint='fp_ref',
        comparison_class='data_baseline',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou', 'gem'],
        seed_evaluations=[
            (b42, {'iou': 0.50, 'gem': 0.40}),
            (b43, {'iou': 0.60, 'gem': 0.50}),
        ],
    )

    val_summary = study.summarize_entry_validation(ref_entry)
    assert val_summary['metric'] == 'iou'
    assert val_summary['mean'] == pytest.approx(0.65)
    assert val_summary['n'] == 2
    assert val_summary['representative_seed'] == 42
    assert val_summary['representative_value'] == pytest.approx(0.60)
    assert 'gem' not in val_summary

    c42 = _make_completed_run(
        exp_root / 'results',
        seed=42,
        val_metric=0.75,
        config_override={'session': {'seed': 42}, 'models': {'ch': 16}},
    )
    c43 = _make_completed_run(
        exp_root / 'results',
        seed=43,
        val_metric=0.81,
        config_override={'session': {'seed': 43}, 'models': {'ch': 16}},
    )
    cand_entry = cat.append(
        entry_id='cand_01',
        baseline_name='tuned',
        spec_fingerprint='fp_cand',
        comparison_class='tuning_experiment',
        representative_policy='median_seed',
        selection_metric='iou',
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
    assert cmp_max['metrics']['iou']['per_seed_deltas'] == {
        42: pytest.approx(0.12),
        43: pytest.approx(0.08),
    }
    assert cmp_max['metrics']['gem']['mean_delta'] == pytest.approx(-0.05)
    assert cmp_max['metrics']['gem']['improved'] is False

    cmp_min = study.compare_entries(cand_entry, ref_entry, track_mode='min')
    assert cmp_min['metrics']['gem']['improved'] is True
    assert cmp_min['metrics']['iou']['improved'] is False

    d42 = _make_completed_run(
        exp_root / 'results',
        seed=42,
        val_metric=0.80,
        data_identity={
            'prepared_splits_sha256': 'other_splits',
            'prepared_schema_sha256': 'schema_hash_1',
        },
    )
    other_data_entry = cat.append(
        entry_id='other_data',
        baseline_name='other',
        spec_fingerprint='fp_other',
        comparison_class='data_baseline',
        representative_policy='median_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(d42, {'iou': 0.80})],
    )
    with pytest.raises(artifacts.ArtifactError, match='data_identity'):
        study.compare_entries(other_data_entry, ref_entry)


# ----- private helpers
def _make_completed_run(
    results_root: pathlib.Path,
    *,
    seed: int,
    val_metric: float,
    config_override: dict | None = None,
    data_identity: dict[str, str | None] | None = None,
    status: str = 'COMPLETED',
    metric_name: str = 'iou',
    create_ckpt: bool = True,
) -> artifacts.SessionPaths:
    '''Create a synthetic completed run folder with valid `RunRecord`.'''
    run = artifacts.SessionPaths.allocate_run(
        results_root
    ).init_pipeline_folders()
    cfg = config_override or {
        'session': {'seed': seed, 'device': 'cpu'},
        'models': {'ch': 8},
    }
    if 'session' in cfg:
        cfg = {
            **cfg,
            'session': {**cfg['session'], 'seed': seed},
        }

    resolved_data = data_identity or {
        'prepared_splits_sha256': 'splits_hash_1',
        'prepared_schema_sha256': 'schema_hash_1',
    }
    identity = session.RunRecord.build_identity(
        config_dict=cfg,
        seed=seed,
        deterministic=True,
        data_identity=resolved_data,
        environment={'device': 'cpu'},
        framework={
            'landseg_version': 'v0.7.0',
            'git_commit': 'abc1234',
            'git_dirty': False,
        },
        started_at='2026-01-01T00:00:00',
    )
    ckpt = run.best_checkpoint('single_epoch')
    if create_ckpt:
        ckpt.write_bytes(b'pt-bytes')

    rec = session.RunRecord.start(
        run=run,
        identity=identity,
        selection_metric_name=metric_name,
    )
    if status == 'COMPLETED':
        rec.finalize(
            status='COMPLETED',
            final_checkpoint=ckpt if create_ckpt else None,
            selection_metric_value=val_metric,
            tracker_run_id=f'mlflow-{seed}',
            duration_sec=12.5,
            completed_at='2026-01-01T00:05:00',
        )
    else:
        rec.finalize(
            status=status,  # type: ignore[arg-type]
            final_checkpoint=None,
            selection_metric_value=None,
        )
    return run
