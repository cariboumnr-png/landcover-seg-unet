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
Structured session run record envelope (`run_record/v0.1.0`).

Persists immutable run identity (configuration, fingerprints, framework
provenance, data identity, seed, and environment) when training starts
and updates only terminal status and result fields at finalization.

Public APIs:
    - `RunRecord`: Reader, initializer, and finalizer for run records.
    - `RunRecordStatusLiteral`: Active and terminal status literals.
    - `SCHEMA_ID`: Versioned schema identifier for run records.
    - `TERMINAL_STATUSES`: Valid terminal statuses for training runs.
    - `TerminalStatusLiteral`: Literal type for terminal run statuses.
    - `compute_data_identity`: SHA-256 digests of prepared artifacts.
    - `strip_seed_from_config`: Deep-copy config without `session.seed`.
'''

# standard imports
import copy
import datetime
import json
import pathlib
import time
import typing
# local imports
import landseg
import landseg._constants as c
import landseg.artifacts as artifacts
import landseg.runtime as runtime
import landseg.session.orchestration.catalog as catalog


# ----- public constants
SCHEMA_ID = 'run_record/v0.1.0'
TERMINAL_STATUSES: tuple[str, ...] = (
    'COMPLETED',
    'PRUNED',
    'FAILED',
    'INTERRUPTED',
)


# ----- public types
TerminalStatusLiteral = typing.Literal[
    'COMPLETED',
    'PRUNED',
    'FAILED',
    'INTERRUPTED',
]
RunRecordStatusLiteral = typing.Literal[
    'RUNNING',
    'COMPLETED',
    'PRUNED',
    'FAILED',
    'INTERRUPTED',
]


# ----- public classes
class RunRecord:
    '''
    Run-scoped provenance and outcome record backed by `SessionPaths`.

    Separates write-once `identity` metadata persisted at start from
    mutable finalization fields filled in when training exits.
    '''

    def __init__(
        self,
        *,
        run: artifacts.SessionPaths,
        payload: dict[str, typing.Any],
        started_perf: float | None = None,
    ) -> None:
        '''
        Initialize an in-memory wrapper around a `run_record` payload.

        Args:
            run:
                Bound `SessionPaths` instance for the target session.
            payload:
                Loaded or newly initialized run record dictionary.
            started_perf:
                Optional monotonic `time.perf_counter()` start value
                used to compute wall-clock `duration_sec` on finalize.
        '''
        self._run = run
        self._run_folder = run.effective_run_folder
        self._fpath = run.run_record
        self._payload = copy.deepcopy(payload)
        self._started_perf = started_perf

    @staticmethod
    def build_identity(  # pylint: disable=too-many-arguments
        *,
        config_dict: dict[str, typing.Any],
        seed: int | None,
        deterministic: bool,
        environment: dict[str, typing.Any],
        data_identity: dict[str, str | None] | None = None,
        preparation_paths: artifacts.PreparationPaths | None = None,
        framework: dict[str, typing.Any] | None = None,
        started_at: str | None = None,
    ) -> dict[str, typing.Any]:
        '''
        Build an immutable JSON-normalized `identity` block.

        Args:
            config_dict:
                Resolved root configuration dictionary.
            seed:
                Session seed configured for this run.
            deterministic:
                Whether deterministic PyTorch algorithms were requested.
            environment:
                Compute environment snapshot from
                `runtime.collect_environment_info`.
            data_identity:
                Optional precomputed prepared dataset SHA-256 digests.
            preparation_paths:
                Optional `PreparationPaths` used to hash prepared splits
                and schema when `data_identity` is omitted.
            framework:
                Optional framework provenance override with
                `landseg_version`, `git_commit`, and `git_dirty`.
            started_at:
                Optional ISO-8601 start timestamp override.

        Returns:
            dict[str, typing.Any]:
                JSON-normalized immutable identity dictionary.
        '''
        normalized_cfg = _normalize_json(config_dict)
        resolved_data_identity = (
            dict(data_identity)
            if data_identity is not None
            else compute_data_identity(preparation_paths)
        )
        resolved_framework = (
            dict(framework)
            if framework is not None
            else {
                'landseg_version': landseg.__version__,
                'git_commit': runtime.get_git_commit(),
                'git_dirty': runtime.is_git_dirty(),
            }
        )
        return _normalize_json({
            'config': normalized_cfg,
            'config_fingerprint': artifacts.compute_fingerprint(
                normalized_cfg
            ),
            'config_fingerprint_no_seed': artifacts.compute_fingerprint(
                strip_seed_from_config(normalized_cfg)
            ),
            'framework': resolved_framework,
            'data_identity': resolved_data_identity,
            'seed': seed,
            'deterministic': bool(deterministic),
            'environment': dict(environment),
            'started_at': started_at or _now_iso(),
        })

    @classmethod
    def start(
        cls,
        *,
        run: artifacts.SessionPaths,
        identity: dict[str, typing.Any],
        selection_metric_name: str,
        tracker_run_id: str | None = None,
    ) -> 'RunRecord':
        '''
        Persist the initial `RUNNING` run record envelope on disk.

        Args:
            run:
                Bound `SessionPaths` instance for the active run.
            identity:
                Immutable identity dictionary built via
                `RunRecord.build_identity`.
            selection_metric_name:
                Metric name configured for best-checkpoint selection.
            tracker_run_id:
                Optional external experiment tracker run identifier.

        Returns:
            RunRecord:
                Initialized and persisted run record handle.
        '''
        payload = {
            'schema_id': SCHEMA_ID,
            'identity': _normalize_json(identity),
            'status': 'RUNNING',
            'final_checkpoint': None,
            'selection_metric_name': selection_metric_name,
            'selection_metric_value': None,
            'tracker_run_id': tracker_run_id,
            'duration_sec': None,
            'completed_at': None,
        }
        ctrl = artifacts.Controller[dict[str, typing.Any]](
            run.run_record,
            schema_id=SCHEMA_ID,
        )
        ctrl.persist(payload)
        return cls(
            run=run,
            payload=payload,
            started_perf=time.perf_counter(),
        )

    @classmethod
    def from_run(cls, run: artifacts.SessionPaths) -> 'RunRecord':
        '''
        Load and validate an existing run record from `run`.

        Args:
            run:
                Bound `SessionPaths` instance containing the run record.

        Returns:
            RunRecord:
                Validated run record instance.

        Raises:
            artifacts.ArtifactError:
                If the run record is missing, corrupt, or invalid.
        '''
        ctrl = artifacts.Controller[dict[str, typing.Any]](
            run.run_record,
            schema_id=SCHEMA_ID,
        )
        payload = ctrl.fetch()
        _validate_payload(payload, run.run_record)
        return cls(run=run, payload=payload)

    def finalize(  # pylint: disable=too-many-arguments
        self,
        *,
        status: TerminalStatusLiteral,
        final_checkpoint: pathlib.Path | str | None = None,
        selection_metric_name: str | None = None,
        selection_metric_value: float | None = None,
        tracker_run_id: str | None = None,
        duration_sec: float | None = None,
        completed_at: str | None = None,
    ) -> dict[str, typing.Any]:
        '''
        Finalize outcome fields while preserving `identity`.

        Reloads the persisted record, mutates only terminal status and
        outcome fields, verifies `identity` has not changed, and writes
        back through `artifacts.Controller`.

        Args:
            status:
                Terminal run status (`'COMPLETED'`, `'PRUNED'`,
                `'FAILED'`, or `'INTERRUPTED'`).
            final_checkpoint:
                Path to selected final checkpoint, or `None`.
            selection_metric_name:
                Optional override for selection metric name.
            selection_metric_value:
                Tracked scalar value for the final checkpoint, if any.
            tracker_run_id:
                Optional experiment tracker run identifier.
            duration_sec:
                Optional wall-clock duration override in seconds.
            completed_at:
                Optional ISO-8601 completion timestamp override.

        Returns:
            dict[str, typing.Any]:
                Copy of the persisted finalized payload.

        Raises:
            ValueError:
                If `status` is not a recognized terminal status.
            artifacts.ArtifactError:
                If the persisted record is invalid or missing.
        '''
        if status not in TERMINAL_STATUSES:
            raise ValueError(
                f'Invalid terminal status {status!r}; expected one of '
                f'{TERMINAL_STATUSES}'
            )

        ctrl = artifacts.Controller[dict[str, typing.Any]](
            self._fpath,
            schema_id=SCHEMA_ID,
        )
        existing = ctrl.fetch()
        _validate_payload(existing, self._fpath)
        identity_before = json.dumps(existing['identity'], sort_keys=True)

        resolved_duration = duration_sec
        if resolved_duration is None and self._started_perf is not None:
            resolved_duration = max(
                0.0,
                round(time.perf_counter() - self._started_perf, 6),
            )

        existing['status'] = status
        existing['final_checkpoint'] = catalog.to_rel_posix(
            final_checkpoint,
            self._run_folder,
        )
        if selection_metric_name is not None:
            existing['selection_metric_name'] = selection_metric_name
        existing['selection_metric_value'] = catalog.sanitize_float(
            selection_metric_value
        )
        if tracker_run_id is not None:
            existing['tracker_run_id'] = tracker_run_id
        existing['duration_sec'] = catalog.sanitize_float(resolved_duration)
        existing['completed_at'] = completed_at or _now_iso()

        identity_after = json.dumps(existing['identity'], sort_keys=True)
        assert identity_before == identity_after
        ctrl.persist(existing)
        self._payload = existing
        return copy.deepcopy(existing)

    # ----- read-only properties
    @property
    def run(self) -> artifacts.SessionPaths:
        '''Return the bound `SessionPaths` handle.'''
        return self._run

    @property
    def payload(self) -> dict[str, typing.Any]:
        '''Return a deep copy of the full record dictionary.'''
        return copy.deepcopy(self._payload)

    @property
    def identity(self) -> dict[str, typing.Any]:
        '''Return a deep copy of the immutable identity block.'''
        return copy.deepcopy(self._payload['identity'])

    @property
    def status(self) -> str:
        '''Return current run status string.'''
        return str(self._payload['status'])

    @property
    def final_checkpoint_rel(self) -> str | None:
        '''Return stored run-relative POSIX checkpoint path, if any.'''
        raw = self._payload.get('final_checkpoint')
        return str(raw) if isinstance(raw, str) else None

    @property
    def final_checkpoint(self) -> pathlib.Path | None:
        '''Resolve final checkpoint path relative to the run folder.'''
        return catalog.from_rel_posix(
            self._payload.get('final_checkpoint'),
            self._run_folder,
        )

    @property
    def selection_metric_name(self) -> str | None:
        '''Return selection metric name recorded on the run.'''
        name = self._payload.get('selection_metric_name')
        return str(name) if isinstance(name, str) else None

    @property
    def selection_metric_value(self) -> float | None:
        '''Return sanitized selection metric value, if recorded.'''
        return catalog.sanitize_float(
            self._payload.get('selection_metric_value')
        )

    @property
    def tracker_run_id(self) -> str | None:
        '''Return recorded experiment tracker run ID, if any.'''
        rid = self._payload.get('tracker_run_id')
        return str(rid) if isinstance(rid, str) else None

    @property
    def config_fingerprint(self) -> str:
        '''Return SHA-256 fingerprint of the resolved configuration.'''
        return str(self._payload['identity']['config_fingerprint'])

    @property
    def config_fingerprint_no_seed(self) -> str:
        '''Return config fingerprint computed without `session.seed`.'''
        return str(self._payload['identity']['config_fingerprint_no_seed'])

    @property
    def data_identity(self) -> dict[str, str | None]:
        '''Return copy of the prepared dataset identity dictionary.'''
        return dict(self._payload['identity']['data_identity'])

    @property
    def started_at(self) -> str | None:
        '''Return run start timestamp string.'''
        ts = self._payload['identity'].get('started_at')
        return str(ts) if isinstance(ts, str) else None

    @property
    def completed_at(self) -> str | None:
        '''Return run completion timestamp string, if finalized.'''
        ts = self._payload.get('completed_at')
        return str(ts) if isinstance(ts, str) else None

    @property
    def duration_sec(self) -> float | None:
        '''Return recorded wall-clock run duration in seconds, if any.'''
        return catalog.sanitize_float(self._payload.get('duration_sec'))


# ----- public functions
def strip_seed_from_config(
    config_dict: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    '''
    Return a deep copy of `config_dict` with `session.seed` removed.

    Args:
        config_dict:
            Resolved configuration dictionary.

    Returns:
        dict[str, typing.Any]:
            Cloned configuration dictionary without `session.seed`.
    '''
    stripped = copy.deepcopy(config_dict)
    session_cfg = stripped.get('session')
    if isinstance(session_cfg, dict):
        session_cfg.pop('seed', None)
    return stripped


def compute_data_identity(
    preparation_paths: artifacts.PreparationPaths | None,
) -> dict[str, str | None]:
    '''
    Compute SHA-256 hashes of prepared splits and dataset schema JSONs.

    Args:
        preparation_paths:
            Canonical `PreparationPaths` for the training run, or
            `None`.

    Returns:
        dict[str, str | None]:
            Mapping containing `'prepared_splits_sha256'` and
            `'prepared_schema_sha256'`.
    '''
    if preparation_paths is None:
        return {
            'prepared_splits_sha256': None,
            'prepared_schema_sha256': None,
        }
    splits_fp = preparation_paths.splits_prepared_blocks
    schema_fp = preparation_paths.schema
    return {
        'prepared_splits_sha256': (
            artifacts.Controller.get_sha256(splits_fp)
            if splits_fp.is_file()
            else None
        ),
        'prepared_schema_sha256': (
            artifacts.Controller.get_sha256(schema_fp)
            if schema_fp.is_file()
            else None
        ),
    }


# ----- private helpers
def _normalize_json(value: typing.Any) -> typing.Any:
    '''Round-trip value via JSON so all structures are JSON primitives.'''
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _now_iso() -> str:
    '''Return current local timestamp matching repo conventions.'''
    return datetime.datetime.now().strftime(c.TF_ISO8601)


def _validate_payload(payload: typing.Any, source: pathlib.Path) -> None:
    '''Validate structural fields of a loaded run record payload.'''
    if not isinstance(payload, dict):
        raise artifacts.ArtifactError(
            f'Invalid run record payload in {source}'
        )
    if not isinstance(payload.get('identity'), dict):
        raise artifacts.ArtifactError(
            f'Missing or invalid `identity` block in {source}'
        )
    if not isinstance(payload.get('status'), str):
        raise artifacts.ArtifactError(
            f'Missing or invalid `status` field in {source}'
        )
