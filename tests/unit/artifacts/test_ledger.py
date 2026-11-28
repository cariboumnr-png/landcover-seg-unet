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

'''Unit tests for artifact ledger hashing and run collisions.'''

# local imports
import landseg.artifacts.controller as controller
import landseg.artifacts.ledger as ledger
import landseg.artifacts.paths.session as session_paths


# ----- `compute_fingerprint` tests
def test_compute_fingerprint_deterministic():
    '''
    Given: Two dictionaries with identical contents in different order.
    When: Computing fingerprints.
    Then: Both produce identical SHA-256 digests.
    '''
    payload_a = {'b': 2, 'a': 1, 'nested': {'y': 20, 'x': 10}}
    payload_b = {'a': 1, 'b': 2, 'nested': {'x': 10, 'y': 20}}
    payload_c = {'a': 1, 'b': 3}

    fp_a = ledger.compute_fingerprint(payload_a)
    fp_b = ledger.compute_fingerprint(payload_b)
    fp_c = ledger.compute_fingerprint(payload_c)

    assert isinstance(fp_a, str)
    assert len(fp_a) == 64
    assert fp_a == fp_b
    assert fp_a != fp_c


# ----- `find_run_collision` tests
def test_find_run_collision_missing_manifest(tmp_path):
    '''
    Given: A non-existent runs manifest filepath.
    When: Checking for run collision.
    Then: Return None cleanly without error.
    '''
    missing_fp = tmp_path / 'nonexistent_manifest.json'
    result = ledger.find_run_collision('any_hash', missing_fp)
    assert result is None


def test_find_run_collision_status_filtering(tmp_path):
    '''
    Given: A runs manifest with SUCCESS, FAILED, and SKIPPED runs.
    When: Checking collisions with varied fingerprints and statuses.
    Then: Return colliding UID only for SUCCESS runs by default.
    '''
    manifest_fp = tmp_path / 'runs_manifest.json'
    manifest_data = {
        'run_success': {
            'run_uid': 'run_success',
            'fingerprint': 'hash_success',
            'status': 'SUCCESS',
        },
        'run_failed': {
            'run_uid': 'run_failed',
            'fingerprint': 'hash_failed',
            'status': 'FAILED',
        },
        'run_skipped': {
            'run_uid': 'run_skipped',
            'fingerprint': 'hash_skipped',
            'status': 'SKIPPED',
        },
    }
    controller.Controller[dict](manifest_fp).persist(manifest_data)

    # successful run matches
    found = ledger.find_run_collision('hash_success', manifest_fp)
    assert found == 'run_success'

    # failed run is ignored under default success_status='SUCCESS'
    found_failed = ledger.find_run_collision('hash_failed', manifest_fp)
    assert found_failed is None

    # skipped run is ignored under default success_status='SUCCESS'
    found_skipped = ledger.find_run_collision('hash_skipped', manifest_fp)
    assert found_skipped is None

    # non-existent hash returns None
    found_none = ledger.find_run_collision('unknown_hash', manifest_fp)
    assert found_none is None

    # custom success_status matches target status
    found_custom = ledger.find_run_collision(
        'hash_skipped', manifest_fp, success_status='SKIPPED'
    )
    assert found_custom == 'run_skipped'


def test_find_run_collision_scans_session_run_records(tmp_path):
    '''
    Given: A session results directory with `COMPLETED` and `FAILED`
        `run_record.json` envelopes.
    When: Calling `find_run_collision` with `config_fingerprint` and
        optional `data_identity`.
    Then: Return matching `COMPLETED` run ID only when both fingerprint
        and data identity match.
    '''
    results_root = tmp_path / 'results'
    data_a = {
        'prepared_splits_sha256': 'splits_a',
        'prepared_schema_sha256': 'schema_a',
    }
    data_b = {
        'prepared_splits_sha256': 'splits_b',
        'prepared_schema_sha256': 'schema_a',
    }

    run1 = session_paths.SessionPaths.allocate_run(
        results_root
    ).init_pipeline_folders()
    controller.Controller[dict](run1.run_record).persist({
        'schema_id': 'run_record/v0.1.0',
        'status': 'FAILED',
        'identity': {'config_fingerprint': 'fp_1', 'data_identity': data_a},
    })

    run2 = session_paths.SessionPaths.allocate_run(
        results_root
    ).init_pipeline_folders()
    controller.Controller[dict](run2.run_record).persist({
        'schema_id': 'run_record/v0.1.0',
        'status': 'COMPLETED',
        'identity': {'config_fingerprint': 'fp_1', 'data_identity': data_a},
    })

    assert (
        ledger.find_run_collision(
            'fp_1',
            results_root,
            success_status='COMPLETED',
            data_identity=data_a,
        )
        == 'run_0002'
    )
    assert (
        ledger.find_run_collision(
            'fp_1',
            results_root,
            success_status='COMPLETED',
            data_identity=data_b,
        )
        is None
    )
