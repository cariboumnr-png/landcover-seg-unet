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

'''
Run ledger utilities and deterministic payload fingerprinting.

Provides centralized helpers for computing canonical cryptographic
fingerprints of run specifications and detecting collisions with
completed runs in pipeline run manifests.

Public APIs:
    - `compute_fingerprint`: Deterministic SHA-256 hash of payload.
    - `find_run_collision`: Search runs manifest for matching run.
'''

# standard imports
import hashlib
import json
import pathlib
import typing
# local imports
import landseg.artifacts.controller as controller
import landseg.artifacts.paths.session as session_paths


# ----- public functions
def compute_fingerprint(payload: typing.Any) -> str:
    '''
    Compute deterministic SHA-256 fingerprint from serializable data.

    Serializes the input payload with sorted JSON keys to guarantee a
    canonical string representation before computing the digest.

    Args:
        payload:
            JSON-serializable data structure (dict, list, primitive).

    Returns:
        str:
            Hexadecimal SHA-256 digest string.
    '''
    canonical_repr = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical_repr.encode('utf-8')).hexdigest()


def find_run_collision(
    fingerprint: str,
    manifest_fpath: pathlib.Path,
    *,
    success_status: str = 'SUCCESS',
    data_identity: dict[str, str | None] | None = None,
) -> str | None:
    '''
    Check whether an existing completed run matches `fingerprint`.

    Supports both legacy runs ledger JSON manifests and session results
    directories containing `SessionPaths` run folders with run records.

    Args:
        fingerprint:
            Deterministic SHA-256 hash string of the run identity.
        manifest_fpath:
            Runs manifest JSON file path or session results root path.
        success_status:
            Expected status string representing an active completed run.
        data_identity:
            Optional prepared-data identity dictionary matched against
            session run records when inspecting a session root.

    Returns:
        str | None:
            Colliding run identifier if found, otherwise None.
    '''
    fpath = pathlib.Path(manifest_fpath)
    if not fpath.exists():
        return None
    if fpath.is_dir():
        return _find_session_run_collision(
            fingerprint,
            fpath,
            success_status=success_status,
            data_identity=data_identity,
        )

    ctrl = controller.Controller[dict[str, dict[str, typing.Any]]](fpath)
    manifest = ctrl.fetch() or {}

    for run_uid, record in manifest.items():
        if (
            record.get('fingerprint') == fingerprint
            and record.get('status') == success_status
        ):
            return run_uid

    return None


# ----- private helpers
def _find_session_run_collision(
    fingerprint: str,
    results_root: pathlib.Path,
    *,
    success_status: str,
    data_identity: dict[str, str | None] | None,
) -> str | None:
    '''Scan session runs beneath `results_root` for a matching record.'''
    for run_id in session_paths.SessionPaths.list_runs(results_root):
        run = session_paths.SessionPaths.open_run(results_root, run_id)
        record_fp = run.run_record
        if not record_fp.is_file():
            continue
        try:
            payload = controller.Controller[dict[str, typing.Any]](
                record_fp
            ).fetch()
        except controller.ArtifactError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get('status') != success_status:
            continue
        identity = payload.get('identity')
        if not isinstance(identity, dict):
            continue
        if identity.get('config_fingerprint') != fingerprint:
            continue
        if (
            data_identity is not None
            and identity.get('data_identity') != data_identity
        ):
            continue
        return run.run_id
    return None
