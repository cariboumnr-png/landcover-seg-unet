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
Versioned schema containers for the baseline model catalog.

Public APIs:
    - `BaselineCatalogEntry`: Immutable baseline study catalog entry.
    - `CatalogSeedRun`: Per-seed run provenance and test-split metrics.
    - `ENTRY_SCHEMA_ID`: Schema identifier for catalog entry files.
    - `INDEX_SCHEMA_ID`: Schema identifier for catalog summary index.
    - `LEGACY_ENTRY_SCHEMA_ID`: Legacy v0.1.0 entry schema identifier.
    - `SUPPORTED_ENTRY_SCHEMA_IDS`: Readable catalog entry schema IDs.
    - `now_iso`: Return current local ISO-8601 timestamp string.
'''

# standard imports
import copy
import dataclasses
import datetime
import typing
# local imports
import landseg._constants as c
import landseg.artifacts as artifacts


# ----- public constants
LEGACY_ENTRY_SCHEMA_ID = 'baseline_catalog_entry/v0.1.0'
ENTRY_SCHEMA_ID = 'baseline_catalog_entry/v0.2.0'
SUPPORTED_ENTRY_SCHEMA_IDS: tuple[str, ...] = (
    LEGACY_ENTRY_SCHEMA_ID,
    ENTRY_SCHEMA_ID,
)
INDEX_SCHEMA_ID = 'baseline_catalog_index/v0.1.0'


# ----- private constants
_REQUIRED_ENTRY_KEYS: tuple[str, ...] = (
    'schema_id',
    'entry_id',
    'baseline_name',
    'spec_fingerprint',
    'config_fingerprint_no_seed',
    'comparison_class',
    'supersedes',
    'framework',
    'data_identity',
    'selection_metric',
    'evaluation_metrics',
    'representative_policy',
    'representative_run',
    'runs',
    'metrics_summary',
    'created_at',
)


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class CatalogSeedRun:  # pylint: disable=too-many-instance-attributes
    '''Per-seed training run provenance and test-split metrics.'''
    seed: int
    run_id: str
    run_folder: str
    status: str
    config_fingerprint: str
    checkpoint: str
    selection_metric_value: float
    evaluation_metrics: dict[str, float]
    tracker_run_id: str | None = None
    duration_sec: float | None = None

    @property
    def as_dict(self) -> dict[str, typing.Any]:
        '''Return JSON-serializable dictionary representation.'''
        return {
            'seed': int(self.seed),
            'run_id': str(self.run_id),
            'run_folder': str(self.run_folder),
            'status': str(self.status),
            'config_fingerprint': str(self.config_fingerprint),
            'checkpoint': str(self.checkpoint),
            'selection_metric_value': float(self.selection_metric_value),
            'evaluation_metrics': {
                str(k): float(v) for k, v in self.evaluation_metrics.items()
            },
            'tracker_run_id': self.tracker_run_id,
            'duration_sec': self.duration_sec,
        }


@dataclasses.dataclass(frozen=True)
class BaselineCatalogEntry:  # pylint: disable=too-many-instance-attributes
    '''Versioned append-only baseline study catalog entry.'''
    entry_id: str
    baseline_name: str
    spec_fingerprint: str
    config_fingerprint_no_seed: str
    comparison_class: str
    supersedes: str | None
    framework: dict[str, typing.Any]
    data_identity: dict[str, str | None]
    selection_metric: str
    evaluation_metrics: list[str]
    representative_policy: str
    representative_run: dict[str, typing.Any]
    runs: list[dict[str, typing.Any]]
    metrics_summary: dict[str, dict[str, float | int]]
    created_at: str
    resolved_config: dict[str, typing.Any] | None = None
    source_sweep: dict[str, typing.Any] | None = None
    schema_id: str = ENTRY_SCHEMA_ID

    @property
    def as_dict(self) -> dict[str, typing.Any]:
        '''Return a deep-copied dictionary ready for JSON serialization.'''
        return copy.deepcopy({
            'schema_id': self.schema_id,
            'entry_id': self.entry_id,
            'baseline_name': self.baseline_name,
            'spec_fingerprint': self.spec_fingerprint,
            'config_fingerprint_no_seed': self.config_fingerprint_no_seed,
            'comparison_class': self.comparison_class,
            'supersedes': self.supersedes,
            'framework': self.framework,
            'data_identity': self.data_identity,
            'selection_metric': self.selection_metric,
            'evaluation_metrics': self.evaluation_metrics,
            'representative_policy': self.representative_policy,
            'representative_run': self.representative_run,
            'runs': self.runs,
            'metrics_summary': self.metrics_summary,
            'resolved_config': self.resolved_config,
            'source_sweep': self.source_sweep,
            'created_at': self.created_at,
        })

    @property
    def summary_record(self) -> dict[str, typing.Any]:
        '''Return compact summary record included in the catalog index.'''
        return copy.deepcopy({
            'entry_id': self.entry_id,
            'baseline_name': self.baseline_name,
            'spec_fingerprint': self.spec_fingerprint,
            'config_fingerprint_no_seed': self.config_fingerprint_no_seed,
            'comparison_class': self.comparison_class,
            'supersedes': self.supersedes,
            'framework': self.framework,
            'data_identity': self.data_identity,
            'selection_metric': self.selection_metric,
            'representative_policy': self.representative_policy,
            'representative_run': self.representative_run,
            'metrics_summary': self.metrics_summary,
            'source_sweep': self.source_sweep,
            'created_at': self.created_at,
        })

    @classmethod
    def from_dict(cls, payload: typing.Any) -> 'BaselineCatalogEntry':
        '''
        Validate and deserialize a catalog entry dictionary.

        Args:
            payload:
                Raw JSON dictionary loaded from a catalog entry file.

        Returns:
            BaselineCatalogEntry:
                Validated entry container.

        Raises:
            artifacts.ArtifactError:
                If required keys are missing or structurally invalid.
        '''
        if not isinstance(payload, dict):
            raise artifacts.ArtifactError(
                'Catalog entry payload must be a JSON object'
            )
        missing = [k for k in _REQUIRED_ENTRY_KEYS if k not in payload]
        if missing:
            raise artifacts.ArtifactError(
                f'Catalog entry missing required fields: {missing}'
            )
        schema_id = payload.get('schema_id')
        if schema_id not in SUPPORTED_ENTRY_SCHEMA_IDS:
            raise artifacts.ArtifactError(
                f'Unsupported catalog entry schema_id: {schema_id!r}'
            )
        resolved_cfg = _optional_dict(
            payload.get('resolved_config'),
            'resolved_config',
        )
        src_sweep = _optional_dict(
            payload.get('source_sweep'),
            'source_sweep',
        )
        return cls(
            schema_id=str(schema_id),
            entry_id=str(payload['entry_id']),
            baseline_name=str(payload['baseline_name']),
            spec_fingerprint=str(payload['spec_fingerprint']),
            config_fingerprint_no_seed=str(
                payload['config_fingerprint_no_seed']
            ),
            comparison_class=str(payload['comparison_class']),
            supersedes=payload['supersedes'],
            framework=dict(payload['framework']),
            data_identity=dict(payload['data_identity']),
            selection_metric=str(payload['selection_metric']),
            evaluation_metrics=list(payload['evaluation_metrics']),
            representative_policy=str(payload['representative_policy']),
            representative_run=dict(payload['representative_run']),
            runs=list(payload['runs']),
            metrics_summary=dict(payload['metrics_summary']),
            resolved_config=resolved_cfg,
            source_sweep=src_sweep,
            created_at=str(payload['created_at']),
        )


# ----- public functions
def now_iso() -> str:
    '''Return current local timestamp string matching repo conventions.'''
    return datetime.datetime.now().strftime(c.TF_ISO8601)


# ----- private helpers
def _optional_dict(
    value: typing.Any,
    field_name: str,
) -> dict[str, typing.Any] | None:
    '''Validate an optional JSON dictionary field on a catalog entry.'''
    if value is None:
        return None
    if not isinstance(value, dict):
        raise artifacts.ArtifactError(
            f'Catalog entry {field_name!r} must be a JSON object or null'
        )
    return copy.deepcopy(value)
