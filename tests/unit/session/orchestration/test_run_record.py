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

'''Unit tests for structured `RunRecord` provenance and finalization.'''

# standard imports
import json
# third-party imports
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.session as session
import landseg.session.orchestration.run_record as run_record_mod


# ----- `RunRecord` tests
def test_run_record_start_and_finalize_preserves_identity(tmp_path):
    '''
    Given: Initialized `SessionPaths` and prepared dataset artifacts.
    When: Starting `RunRecord` and finalizing with `COMPLETED`.
    Then: Keep `identity` byte-identical while updating terminal fields.
    '''
    prep_paths = artifacts.PreparationPaths(root=tmp_path / 'prepared')
    prep_paths.root.mkdir(parents=True)
    prep_paths.splits_prepared_blocks.write_text('{"train": ["b0"]}', 'utf-8')
    prep_paths.schema.write_text('{"heads": {"lc": 2}}', 'utf-8')

    run = _make_run(tmp_path / 'results')
    cfg = {'session': {'seed': 42, 'device': 'cpu'}, 'models': {'ch': 8}}
    identity = session.RunRecord.build_identity(
        config_dict=cfg,
        seed=42,
        deterministic=True,
        preparation_paths=prep_paths,
        environment={'device': 'cpu', 'use_amp': False},
        framework={
            'landseg_version': 'v0.6.0',
            'git_commit': 'abc1234',
            'git_dirty': False,
        },
        started_at='2026-01-01T00:00:00',
    )

    rec = session.RunRecord.start(
        run=run,
        identity=identity,
        selection_metric_name='miou',
    )
    raw_start = json.loads(run.run_record.read_text(encoding='utf-8'))
    assert raw_start['schema_id'] == 'run_record/v0.1.0'
    assert raw_start['status'] == 'RUNNING'
    assert raw_start['final_checkpoint'] is None
    assert raw_start['duration_sec'] is None
    assert raw_start['completed_at'] is None
    assert rec.data_identity == {
        'prepared_splits_sha256': artifacts.Controller.get_sha256(
            prep_paths.splits_prepared_blocks
        ),
        'prepared_schema_sha256': artifacts.Controller.get_sha256(
            prep_paths.schema
        ),
    }

    identity_before = json.dumps(raw_start['identity'], sort_keys=True)
    ckpt = run.best_checkpoint('single_epoch')
    ckpt.write_bytes(b'checkpoint-bytes')

    rec.finalize(
        status='COMPLETED',
        final_checkpoint=ckpt,
        selection_metric_value=0.875,
        tracker_run_id='mlflow-run-99',
        completed_at='2026-01-01T00:05:00',
    )

    raw_end = json.loads(run.run_record.read_text(encoding='utf-8'))
    identity_after = json.dumps(raw_end['identity'], sort_keys=True)
    assert identity_after == identity_before
    assert raw_end['status'] == 'COMPLETED'
    assert raw_end['final_checkpoint'] == 'checkpoints/single_epoch_best.pt'
    assert raw_end['selection_metric_name'] == 'miou'
    assert raw_end['selection_metric_value'] == pytest.approx(0.875)
    assert raw_end['tracker_run_id'] == 'mlflow-run-99'
    assert raw_end['completed_at'] == '2026-01-01T00:05:00'

    loaded = session.RunRecord.from_run(run)
    assert loaded.status == 'COMPLETED'
    assert loaded.final_checkpoint_rel == 'checkpoints/single_epoch_best.pt'
    assert loaded.final_checkpoint == ckpt
    assert loaded.selection_metric_name == 'miou'
    assert loaded.selection_metric_value == pytest.approx(0.875)
    assert loaded.tracker_run_id == 'mlflow-run-99'
    assert loaded.duration_sec is not None and loaded.duration_sec >= 0.0
    assert loaded.started_at == '2026-01-01T00:00:00'
    assert loaded.completed_at == '2026-01-01T00:05:00'


def test_config_fingerprint_no_seed_invariant_to_seed():
    '''
    Given: Two configs differing only in `session.seed`.
    When: Building `RunRecord` identities for each seed.
    Then: `config_fingerprint` differs while seedless hashes match.
    '''
    common_kwargs = {
        'deterministic': True,
        'data_identity': {
            'prepared_splits_sha256': 'a' * 64,
            'prepared_schema_sha256': 'b' * 64,
        },
        'environment': {'device': 'cpu'},
        'framework': {
            'landseg_version': 'v0.6.0',
            'git_commit': 'deadbeef',
            'git_dirty': False,
        },
        'started_at': '2026-01-01T00:00:00',
    }
    id_a = session.RunRecord.build_identity(
        config_dict={'session': {'seed': 101}, 'models': {'ch': 4}},
        seed=101,
        **common_kwargs,
    )
    id_b = session.RunRecord.build_identity(
        config_dict={'session': {'seed': 202}, 'models': {'ch': 4}},
        seed=202,
        **common_kwargs,
    )

    assert id_a['config_fingerprint'] != id_b['config_fingerprint']
    assert (
        id_a['config_fingerprint_no_seed']
        == id_b['config_fingerprint_no_seed']
    )


def test_run_record_validation_and_non_finite_metric_sanitization(tmp_path):
    '''
    Given: Persisted `RunRecord` and corrupt or invalid status inputs.
    When: Finalizing with non-finite metric or bad status, or reading
        a malformed file via `from_run`.
    Then: Sanitize non-finite metric to None and raise expected errors.
    '''
    run = _make_run(tmp_path / 'results')
    identity = session.RunRecord.build_identity(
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
    assert identity['data_identity'] == {
        'prepared_splits_sha256': None,
        'prepared_schema_sha256': None,
    }

    rec = session.RunRecord.start(
        run=run,
        identity=identity,
        selection_metric_name='miou',
    )
    with pytest.raises(ValueError, match='Invalid terminal status'):
        rec.finalize(status='SUCCESS')  # type: ignore[arg-type]

    finalized = rec.finalize(
        status='FAILED',
        selection_metric_value=float('-inf'),
    )
    assert finalized['status'] == 'FAILED'
    assert finalized['final_checkpoint'] is None
    assert finalized['selection_metric_value'] is None

    # corrupt schema fails validation on reload
    bad_payload = dict(finalized)
    bad_payload['schema_id'] = 'wrong/v0'
    run.run_record.write_text(json.dumps(bad_payload), encoding='utf-8')
    with pytest.raises(artifacts.ArtifactError):
        run_record_mod.RunRecord.from_run(run)


# ----- private helpers
def _make_run(root):
    '''Allocate and initialize a bound `SessionPaths` directory.'''
    return artifacts.SessionPaths.allocate_run(root).init_pipeline_folders()
