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

'''Boundary contract tests for `landseg.artifacts` (ARCHITECTURE.md §4.4).'''

# standard imports
import builtins
import os
import pathlib
import time
import typing
# third-party imports
import numpy
import pandas
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs


# ----- typed path handles
def test_artifact_paths_hierarchy_overrides_and_from_config(tmp_path):
    '''
    Given: Shared, autonomous, custom, and `RootConfig` stage roots.
    When: Constructing `ArtifactPaths` handles.
    Then: Derive canonical paths, respect overrides, and guard missing.
    '''
    unbound = artifacts.ArtifactPaths()
    with pytest.raises(ValueError, match='data.preparation.output_dpath'):
        _ = unbound.data_preparation

    exp = tmp_path / 'exp'
    art = artifacts.ArtifactPaths.from_exp_root(exp)
    assert art.world_grid.root == exp / 'artifacts' / 'world_grids'
    assert art.data_harmonization.root == exp / 'artifacts' / 'harmonized_data'
    assert art.data_ingestion.root == exp / 'artifacts' / 'ingested_data'
    assert art.data_preparation.root == exp / 'artifacts' / 'prepared_data'
    assert art.session.root == exp / 'sessions'
    assert art.predictions.root == exp / 'predictions'
    assert art.catalog.root == exp / 'artifacts' / 'catalog'
    assert art.sweeps.root == exp / 'artifacts' / 'sweeps'
    assert not exp.exists()

    auto = artifacts.ArtifactPaths(
        preparation_root=tmp_path / 'prepared',
        session_root=tmp_path / 'run_42',
        knowledge_root=tmp_path / 'knowledge',
    )
    assert auto.data_preparation.root == tmp_path / 'prepared'
    assert auto.session.root == tmp_path / 'run_42'
    assert auto.knowledge is not None
    assert auto.knowledge.root == tmp_path / 'knowledge'
    assert auto.root is None

    cfg = configs.RootConfig()
    cfg.execution.exp_root = str(exp)
    cfg.study.sweep.sweeps_dpath = str(tmp_path / 'custom_sweeps')
    cfg.study.sweep.catalog_dpath = str(tmp_path / 'custom_catalog')
    cfg.inference.output_dpath = str(tmp_path / 'custom_preds')
    from_cfg = artifacts.ArtifactPaths.from_config(cfg)
    assert from_cfg.sweeps.root == tmp_path / 'custom_sweeps'
    assert from_cfg.catalog.root == tmp_path / 'custom_catalog'
    assert from_cfg.predictions.root == tmp_path / 'custom_preds'


def test_harmonization_and_ingestion_run_handles(tmp_path):
    '''
    Given: `HarmonizationPaths` and `IngestionPaths` roots.
    When: Allocating, listing, opening, and querying stage run paths.
    Then: Guard unbound roots, sort runs numerically, and resolve paths.
    '''
    harm_root = tmp_path / 'harm'
    unbound = artifacts.HarmonizationPaths.from_root(root=harm_root)
    assert not unbound.is_run_bound
    with pytest.raises(artifacts.ArtifactError, match='not bound'):
        _ = unbound.effective_run_folder

    run1 = artifacts.HarmonizationPaths.allocate_run(
        root=harm_root
    ).init_pipeline_folders()
    run2 = artifacts.HarmonizationPaths.allocate_run(
        root=harm_root
    ).init_pipeline_folders()
    assert run1.run_id == 'run_0001'
    assert run2.run_id == 'run_0002'
    assert artifacts.HarmonizationPaths.list_runs(harm_root) == [
        'run_0001',
        'run_0002',
    ]
    now = time.time()
    os.utime(run2.effective_run_folder, (now - 100, now - 100))
    os.utime(run1.effective_run_folder, (now + 100, now + 100))
    assert (
        artifacts.HarmonizationPaths.open_run(harm_root).run_id == 'run_0002'
    )
    assert (
        artifacts.HarmonizationPaths.open_run(harm_root, 1).run_id
        == 'run_0001'
    )

    ing = artifacts.IngestionPaths.allocate_run(
        root=tmp_path / 'ing'
    ).init_pipeline_folders()
    assert ing.domains.domain_map_fpath('eco.tif').name == 'eco.json'
    assert (
        ing.domains.mapped_tiles_fpath('eco.tif', 'g1').name
        == 'eco_tiles_g1.npz'
    )


def test_preparation_paths_validation(tmp_path):
    '''
    Given: A `PreparationPaths` handle over missing or incomplete roots.
    When: Calling `validate()`.
    Then: Require existing root and schema marker before returning self.
    '''
    prep = artifacts.PreparationPaths(root=tmp_path / 'prep')
    with pytest.raises(artifacts.ArtifactError, match='Root does not exist'):
        prep.validate()
    prep.root.mkdir(parents=True)
    with pytest.raises(artifacts.ArtifactError, match='Preparation schema'):
        prep.validate()
    prep.schema.write_text('{}', encoding='utf-8')
    assert prep.validate() is prep


def test_session_paths_checkpoints_and_run_resolution(tmp_path):
    '''
    Given: Sequential `SessionPaths` runs under an experiment root.
    When: Querying checkpoint paths and calling `resolve_session_run`.
    Then: Format checkpoint filenames and resolve latest or explicit run.
    '''
    exp_root = tmp_path / 'exp_sess'
    s1 = artifacts.SessionPaths.allocate_run(
        exp_root / 'sessions'
    ).init_pipeline_folders()
    s2 = artifacts.SessionPaths.allocate_run(
        exp_root / 'sessions'
    ).init_pipeline_folders()
    assert s1.best_checkpoint('model').name == 'model_best.pt'
    assert s1.last_checkpoint('model').name == 'model_last.pt'
    assert (
        artifacts.resolve_session_run(exp_root).effective_run_folder
        == s2.effective_run_folder
    )
    assert (
        artifacts.resolve_session_run(exp_root, run_id=1).effective_run_folder
        == s1.effective_run_folder
    )

    # Legacy `results/` layout resolves when `sessions/` is absent,
    # and `sessions/` takes precedence when both contain runs.
    legacy_exp = tmp_path / 'exp_legacy'
    legacy_run = artifacts.SessionPaths.allocate_run(
        legacy_exp / 'results'
    ).init_pipeline_folders()
    assert (
        artifacts.resolve_session_run(legacy_exp).effective_run_folder
        == legacy_run.effective_run_folder
    )
    new_run = artifacts.SessionPaths.allocate_run(
        legacy_exp / 'sessions'
    ).init_pipeline_folders()
    assert (
        artifacts.resolve_session_run(legacy_exp).effective_run_folder
        == new_run.effective_run_folder
    )


def test_knowledge_catalog_and_sweep_paths(tmp_path):
    '''
    Given: `KnowledgePaths`, `CatalogPaths`, and `SweepPaths`.
    When: Resolving artifact paths, validating layouts, and checking names.
    Then: Enforce directory markers and reject path traversal names.
    '''
    kp = artifacts.KnowledgePaths(root=tmp_path / 'knowledge')
    with pytest.raises(artifacts.ArtifactError, match='Knowledge root'):
        kp.validate()
    prof_dir = kp.profile_dpath('boreal')
    prof_dir.mkdir(parents=True)
    kp.similarity_matrix_fpath('boreal').write_text('m', encoding='utf-8')
    kp.embeddings_fpath('boreal').write_text('e', encoding='utf-8')
    kp.metadata_fpath('boreal').write_text('{}', encoding='utf-8')
    assert kp.validate(profile='boreal') is kp

    art = artifacts.ArtifactPaths.from_exp_root(tmp_path / 'exp')
    cat = art.catalog
    cat.init_folders()
    entry_fp = cat.entry_fpath('entry_001')
    artifacts.Controller[dict](entry_fp).persist({'ok': True})
    assert cat.list_entries() == [entry_fp]
    with pytest.raises(artifacts.ArtifactError, match='Invalid catalog entry'):
        cat.entry_fpath('../escape')

    swp = art.sweeps
    swp.init_folders()
    assert swp.summary('s1') == swp.root / 's1' / 'sweep_summary.json'
    assert swp.trials_table('s1') == swp.root / 's1' / 'trials.csv'
    for bad_name in ('', '   ', '_hidden', '../up', 'a/b', 'a\\b'):
        with pytest.raises(
            artifacts.ArtifactError,
            match='Invalid sweep study',
        ):
            swp.summary(bad_name)

    pred = artifacts.PredictionPaths.allocate_run(
        tmp_path / 'preds'
    ).init_pipeline_folders()
    assert pred.run_id == 'run_0001'
    assert pred.record == pred.effective_run_folder / 'prediction_record.json'
    assert pred.log_file == pred.effective_run_folder / 'predict.log'
    assert pred.class_map('species') == (
        pred.effective_run_folder / 'species_class.tif'
    )
    assert pred.confidence_map('species') == (
        pred.effective_run_folder / 'species_confidence.tif'
    )
    assert pred.entropy_map('species') == (
        pred.effective_run_folder / 'species_entropy.tif'
    )
    assert pred.preview_plot('species') == (
        pred.previews / 'species_preview.png'
    )
    assert artifacts.PREDICTION_RECORD_SCHEMA_ID == 'prediction_record/v0.1.0'
    for bad_head in ('', '   ', '_hidden', '../up', 'a/b', 'a\\b'):
        with pytest.raises(
            artifacts.ArtifactError,
            match='Invalid prediction head',
        ):
            pred.class_map(bad_head)


# ----- lifecycle policy and controller
def test_controller_json_schema_lf_and_tamper_detection(tmp_path):
    '''
    Given: A `Controller` managing a schema-validated JSON artifact.
    When: Persisting mismatched schemas, valid payloads, and tampered text.
    Then: Reject bad schemas, write LF-only JSON, and detect tampering.
    '''
    json_fp = tmp_path / 'data.json'
    ctrl_json = artifacts.Controller[dict](
        json_fp,
        schema_id='test_schema/v0.1.0',
    )
    assert ctrl_json.is_valid is False
    with pytest.raises(artifacts.ArtifactError, match='Schema mismatch'):
        ctrl_json.persist({'schema_id': 'wrong/v0.1.0'})

    payload = {'schema_id': 'test_schema/v0.1.0', 'values': [1, 2, 3]}
    ctrl_json.persist(payload)
    assert b'\r\n' not in json_fp.read_bytes()
    assert ctrl_json.is_valid is True
    assert len(ctrl_json.sha256) == 64
    assert ctrl_json.fetch() == payload

    json_fp.write_text('{"key": "tampered"}', encoding='utf-8')
    assert ctrl_json.is_valid is False
    with pytest.raises(artifacts.ArtifactError):
        ctrl_json.fetch()

    geojson_fp = tmp_path / 'grid.geojson'
    ctrl_geojson = artifacts.Controller[dict](geojson_fp)
    geojson_payload = {'type': 'FeatureCollection', 'features': []}
    ctrl_geojson.persist(geojson_payload)
    assert b'\r\n' not in geojson_fp.read_bytes()
    assert ctrl_geojson.is_valid is True
    assert ctrl_geojson.fetch() == geojson_payload


def test_controller_npz_csv_yaml_and_pt_round_trips(tmp_path):
    '''
    Given: `Controller` instances for NPZ, CSV, YAML, and PT formats.
    When: Persisting and fetching payloads across each supported format.
    Then: Preserve payload parity, use LF text writes, and reject empty NPZ.
    '''
    ctrl_npz = artifacts.Controller[dict](tmp_path / 'tiles.npz')
    arr = numpy.array([1, 2, 3])
    ctrl_npz.persist({(0, 0): arr})
    loaded_npz = ctrl_npz.fetch()
    assert loaded_npz is not None
    assert numpy.array_equal(loaded_npz[(0, 0)], arr)
    with pytest.raises(ValueError, match='Cannot save empty dict'):
        ctrl_npz.persist({})

    csv_fp = tmp_path / 'table.csv'
    ctrl_csv = artifacts.Controller[pandas.DataFrame](csv_fp)
    ctrl_csv.persist(pandas.DataFrame({'a': [1, 2], 'b': ['x', 'y']}))
    assert b'\r\n' not in csv_fp.read_bytes()
    loaded_csv = ctrl_csv.fetch()
    assert loaded_csv is not None
    assert list(loaded_csv['a']) == [1, 2]

    yaml_fp = tmp_path / 'config.yaml'
    ctrl_yaml = artifacts.Controller[dict](yaml_fp)
    ctrl_yaml.persist({'a': 1, 'b': 2})
    assert b'\r\n' not in yaml_fp.read_bytes()
    assert ctrl_yaml.fetch() == {'a': 1, 'b': 2}

    ctrl_pt = artifacts.Controller[torch.Tensor](tmp_path / 'tensor.pt')
    t_in = torch.randn(4, 4)
    ctrl_pt.persist(t_in)
    loaded_pt = ctrl_pt.fetch()
    assert loaded_pt is not None
    assert torch.allclose(loaded_pt, t_in)


def test_controller_lifecycle_policies(tmp_path):
    '''
    Given: `LifecyclePolicy` modes across missing and existing artifacts.
    When: Calling `Controller.fetch()`.
    Then: Enforce `LOAD_OR_FAIL`, `BUILD_IF_MISSING`, and `REBUILD` rules.
    '''
    assert len(artifacts.LifecyclePolicy) == 5

    missing_fp = tmp_path / 'missing.json'
    ctrl_missing = artifacts.Controller[dict](missing_fp)
    assert ctrl_missing.fetch(missing_ok=True) is None
    with pytest.raises(artifacts.ArtifactError, match='missing'):
        ctrl_missing.fetch()
    built = artifacts.Controller[dict](
        missing_fp,
        policy=artifacts.LifecyclePolicy.BUILD_IF_MISSING,
    )
    assert built.fetch() is None

    existing_fp = tmp_path / 'existing.json'
    artifacts.Controller[dict](existing_fp).persist({'status': 'ok'})
    rebuilt = artifacts.Controller[dict](
        existing_fp,
        policy=artifacts.LifecyclePolicy.REBUILD,
    )
    assert rebuilt.fetch() is None


# ----- scratch staging and npzio envelopes
def test_scratch_staging_and_cleanup(tmp_path, monkeypatch):
    '''
    Given: Scratch directories, staging targets, and orphaned temp files.
    When: Resolving scratch, staging atomically, aborting, and cleaning up.
    Then: Publish only on clean exit and clean staged/expired files.
    '''
    env_dir = tmp_path / 'env_scratch'
    monkeypatch.setenv('LANDSEG_SCRATCH_DIR', str(env_dir))
    assert artifacts.get_scratch_dir() == env_dir.resolve()

    dest = tmp_path / 'dest' / 'published.tif'
    sdir = tmp_path / 'scratch'
    with artifacts.stage_to_scratch(dest, scratch_dir=sdir) as staging:
        assert not dest.exists()
        staging.write_text('ok-payload', encoding='utf-8')
    assert dest.read_text(encoding='utf-8') == 'ok-payload'
    assert not staging.exists()

    fail_dest = tmp_path / 'dest' / 'failed.tif'
    leak_ref = None
    with pytest.raises(ValueError, match='abort'):
        with artifacts.stage_to_scratch(fail_dest, scratch_dir=sdir) as st:
            leak_ref = st
            st.write_text('partial', encoding='utf-8')
            raise ValueError('abort')
    assert not fail_dest.exists()
    assert leak_ref is not None
    assert not leak_ref.exists()

    old_fp = sdir / 'old.tmp'
    new_fp = sdir / 'new.tmp'
    old_fp.write_text('1', encoding='utf-8')
    new_fp.write_text('2', encoding='utf-8')
    past = time.time() - 100
    os.utime(old_fp, (past, past))
    assert artifacts.cleanup_scratch(sdir, max_age_seconds=50) == 1
    assert not old_fp.exists()
    assert new_fp.exists()


def test_savez_compressed_sequential_and_validation(tmp_path, monkeypatch):
    '''
    Given: Array payloads, non-`.npz` paths, and a non-seeking write target.
    When: Calling `savez_compressed`.
    Then: Write valid compressed archives sequentially and reject bad names.
    '''
    fpath = tmp_path / 'block.npz'
    arr = numpy.arange(12, dtype=numpy.float32).reshape(3, 4)
    real_open = builtins.open

    def _guarded_open(file, *args, **kwargs):
        mode = args[0] if args else kwargs.get('mode', 'r')
        if 'w' in mode and pathlib.Path(file) == fpath:
            return _SequentialOnlyFile(pathlib.Path(file), opener=real_open)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', _guarded_open)
    artifacts.savez_compressed(fpath, image=arr, meta='{"ok":true}')
    monkeypatch.undo()

    with numpy.load(fpath) as loaded:
        numpy.testing.assert_array_equal(loaded['image'], arr)
        assert str(loaded['meta']) == '{"ok":true}'

    with pytest.raises(ValueError, match='must end with .npz'):
        artifacts.savez_compressed(tmp_path / 'bad.npy', x=numpy.zeros(2))


# ----- ledger and checkpoints
def test_ledger_fingerprint_and_run_collision_lookup(tmp_path):
    '''
    Given: Nested config payloads plus `FAILED` and `COMPLETED` runs.
    When: Computing fingerprints and scanning for matching runs.
    Then: Produce stable hashes and return only matching `COMPLETED` runs.
    '''
    fp_a = artifacts.compute_fingerprint({'b': 2, 'a': {'y': 2, 'x': 1}})
    fp_b = artifacts.compute_fingerprint({'a': {'x': 1, 'y': 2}, 'b': 2})
    assert len(fp_a) == 64
    assert fp_a == fp_b

    sessions_root = tmp_path / 'sessions'
    assert artifacts.find_run_collision('any', tmp_path / 'missing') is None

    data_a: dict[str, str | None] = {
        'prepared_splits_sha256': 'splits_a',
        'prepared_schema_sha256': 'schema_a',
    }
    r1 = artifacts.SessionPaths.allocate_run(
        sessions_root
    ).init_pipeline_folders()
    artifacts.Controller[dict](r1.run_record).persist({
        'schema_id': 'run_record/v0.1.0',
        'status': 'FAILED',
        'identity': {'config_fingerprint': 'fp_1', 'data_identity': data_a},
    })
    r2 = artifacts.SessionPaths.allocate_run(
        sessions_root
    ).init_pipeline_folders()
    artifacts.Controller[dict](r2.run_record).persist({
        'schema_id': 'run_record/v0.1.0',
        'status': 'COMPLETED',
        'identity': {'config_fingerprint': 'fp_1', 'data_identity': data_a},
    })
    collision = artifacts.find_run_collision(
        'fp_1',
        sessions_root,
        success_status='COMPLETED',
        data_identity=data_a,
    )
    assert collision == 'run_0002'


def test_checkpoint_save_and_load_round_trip(tmp_path, mock_model):
    '''
    Given: A `MultiheadModelLike`, optimizer, scheduler, and metadata.
    When: Calling `save_checkpoint` and `load_checkpoint`.
    Then: Restore weights/state and return matching `CheckpointMeta`.
    '''
    optim = torch.optim.SGD(mock_model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=5)
    ckpt_fp = tmp_path / 'model.pt'
    meta_in: artifacts.CheckpointMeta = {
        'metric': 0.85,
        'epoch': 10,
        'step': 5,
    }
    artifacts.save_checkpoint(
        model=mock_model,
        fpath=ckpt_fp,
        ckpt_meta=meta_in,
        optimizer=optim,
        scheduler=sched,
    )
    meta_out = artifacts.load_checkpoint(
        model=mock_model,
        fpath=ckpt_fp,
        map_device='cpu',
        optimizer=optim,
        scheduler=sched,
    )
    assert meta_out == meta_in


# ----- private helpers
class _SequentialOnlyFile:
    '''Append-only binary writer that rejects random seek jumps.'''

    def __init__(self, fpath: pathlib.Path, opener: typing.Any = open):
        self._fh = opener(fpath, 'wb')

    def __enter__(self) -> '_SequentialOnlyFile':
        return self

    def __exit__(self, *_: typing.Any) -> None:
        self._fh.close()

    def write(self, data: typing.Any) -> int:
        '''Write bytes sequentially.'''
        return self._fh.write(data)

    def flush(self) -> None:
        '''Flush buffered bytes.'''
        self._fh.flush()

    def fileno(self) -> int:
        '''Return underlying OS file descriptor.'''
        return self._fh.fileno()

    def seek(self, offset: int, whence: int = 0) -> int:
        '''Reject any non-noop seek jump.'''
        if whence != 0 or offset != self._fh.tell():
            raise OSError(5, 'Input/output error')
        return offset

    def tell(self) -> int:
        '''Return current file offset.'''
        return self._fh.tell()
