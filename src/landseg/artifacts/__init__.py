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
Top-level namespace for `landseg.artifacts`.

Exposes selected public symbols via lazy resolution to keep import
order simple and circular-free.

Public APIs:
    - `ArtifactError`: Base artifact operational error.
    - `ArtifactPaths`: Generic artifact paths resolver.
    - `CatalogPaths`: Baseline model catalog directory and entry paths.
    - `CheckpointMeta`: Metadata TypedDict for model checkpoints.
    - `Controller`: Base artifact controller.
    - `HarmonizationPaths`: Harmonization artifact directory paths.
    - `IngestionPaths`: Ingestion artifact directory paths.
    - `KnowledgePaths`: Knowledge artifact directory paths.
    - `LifecyclePolicy`: Artifact lifecycle retention policy.
    - `PREDICTION_RECORD_SCHEMA_ID`: Schema ID for prediction records.
    - `PipelineArtifactsPaths`: Base paths dataclass for pipeline runs.
    - `PredictionPaths`: Path manager for `run_XXXX` prediction outputs.
    - `PreparationPaths`: Preparation artifact directory paths.
    - `RunScopedArtifactPaths`: Base handle for `run_XXXX` stages.
    - `SessionPaths`: Session artifact directory paths.
    - `SweepPaths`: Study sweep summary and trial table paths.
    - `WorldGridPaths`: Canonical filesystem paths for world grid runs.
    - `cleanup_scratch`: Remove obsolete temporary files from scratch.
    - `compute_fingerprint`: Deterministic SHA-256 hash of payload.
    - `find_run_collision`: Search runs manifest or records for match.
    - `get_scratch_dir`: Resolve and validate active scratch directory.
    - `load_checkpoint`: Restore model and optimizer checkpoint.
    - `resolve_session_run`: Resolve experiment, sessions, or run path.
    - `save_checkpoint`: Persist model and optimizer checkpoint.
    - `savez_compressed`: Write arrays sequentially to an `.npz` file.
    - `scratch_file`: Context-managed temporary file in scratch storage.
    - `stage_to_scratch`: Stage writes before publishing to target.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'ArtifactError',
    'ArtifactPaths',
    'CatalogPaths',
    'CheckpointMeta',
    'Controller',
    'HarmonizationPaths',
    'IngestionPaths',
    'KnowledgePaths',
    'LifecyclePolicy',
    'PREDICTION_RECORD_SCHEMA_ID',
    'PipelineArtifactsPaths',
    'PredictionPaths',
    'PreparationPaths',
    'RunScopedArtifactPaths',
    'SessionPaths',
    'SweepPaths',
    'WorldGridPaths',
    'cleanup_scratch',
    'compute_fingerprint',
    'find_run_collision',
    'get_scratch_dir',
    'load_checkpoint',
    'resolve_session_run',
    'save_checkpoint',
    'savez_compressed',
    'scratch_file',
    'stage_to_scratch',
]


# for static check
if typing.TYPE_CHECKING:
    from .checkpoint import (
        CheckpointMeta,
        load_checkpoint,
        save_checkpoint,
    )
    from .controller import (
        ArtifactError,
        Controller,
    )
    from .ledger import (
        compute_fingerprint,
        find_run_collision,
    )
    from .paths import (
        ArtifactPaths,
        CatalogPaths,
        HarmonizationPaths,
        IngestionPaths,
        KnowledgePaths,
        PREDICTION_RECORD_SCHEMA_ID,
        PipelineArtifactsPaths,
        PredictionPaths,
        PreparationPaths,
        RunScopedArtifactPaths,
        SessionPaths,
        SweepPaths,
        WorldGridPaths,
        resolve_session_run,
    )
    from .policy import LifecyclePolicy
    from .storage import (
        cleanup_scratch,
        get_scratch_dir,
        savez_compressed,
        scratch_file,
        stage_to_scratch,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.checkpoint': [
        'CheckpointMeta',
        'load_checkpoint',
        'save_checkpoint',
    ],
    '.controller': [
        'ArtifactError',
        'Controller',
    ],
    '.ledger': [
        'compute_fingerprint',
        'find_run_collision',
    ],
    '.paths': [
        'ArtifactPaths',
        'CatalogPaths',
        'HarmonizationPaths',
        'IngestionPaths',
        'KnowledgePaths',
        'PREDICTION_RECORD_SCHEMA_ID',
        'PipelineArtifactsPaths',
        'PredictionPaths',
        'PreparationPaths',
        'RunScopedArtifactPaths',
        'SessionPaths',
        'SweepPaths',
        'WorldGridPaths',
        'resolve_session_run',
    ],
    '.policy': ['LifecyclePolicy'],
    '.storage': [
        'cleanup_scratch',
        'get_scratch_dir',
        'savez_compressed',
        'scratch_file',
        'stage_to_scratch',
    ],
})
