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
Top-level namespace for `landseg.session`.

Exposes selected public APIs via lazy resolution to keep import order
simple and circular-free.

Public APIs:
    - `CheckpointCatalog`: Reader, writer, and resolver for session runs.
    - `ContinuousRunner`: Single-phase training session runner.
    - `CurriculumRunner`: Multi-phase curriculum session runner.
    - `EpochRunner`: Single-epoch execution runner.
    - `RunRecord`: Reader, initializer, and finalizer for run records.
    - `SessionBuildContext`: Runtime context for session building.
    - `SessionConfigShape`: Configuration protocol for session assembly.
    - `SessionLogger`: Session-scoped structured logger.
    - `StripPrediction`: Finalized horizontal prediction strip container.
    - `TiledInferenceEngine`: Batched overlap-blended inference engine.
    - `build_blend_window`: Build 2D float32 spatial weight kernel.
    - `build_session_runner`: Build a configured session runner variant.
    - `compute_data_identity`: SHA-256 digests of prepared artifacts.
    - `run_preview_inference`: Execute stitched preview inference.
    - `select_representative_block`: Select a diverse fallback block.
    - `strip_seed_from_config`: Deep-copy config without `session.seed`.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'CheckpointCatalog',
    'ContinuousRunner',
    'CurriculumRunner',
    'EpochRunner',
    'RunRecord',
    'SessionBuildContext',
    'SessionConfigShape',
    'SessionLogger',
    'StripPrediction',
    'TiledInferenceEngine',
    'build_blend_window',
    'build_session_runner',
    'compute_data_identity',
    'run_preview_inference',
    'select_representative_block',
    'strip_seed_from_config',
]


# for static check
if typing.TYPE_CHECKING:
    from .engine import EpochRunner
    from .factory import (
        SessionBuildContext,
        SessionConfigShape,
        build_session_runner,
    )
    from .inference import (
        StripPrediction,
        TiledInferenceEngine,
        build_blend_window,
    )
    from .logger import SessionLogger
    from .orchestration import (
        CheckpointCatalog,
        ContinuousRunner,
        CurriculumRunner,
        RunRecord,
        compute_data_identity,
        strip_seed_from_config,
    )
    from .preview import (
        run_preview_inference,
        select_representative_block,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.engine': ['EpochRunner'],
    '.factory': [
        'SessionBuildContext',
        'SessionConfigShape',
        'build_session_runner',
    ],
    '.inference': [
        'StripPrediction',
        'TiledInferenceEngine',
        'build_blend_window',
    ],
    '.logger': ['SessionLogger'],
    '.orchestration': [
        'CheckpointCatalog',
        'ContinuousRunner',
        'CurriculumRunner',
        'RunRecord',
        'compute_data_identity',
        'strip_seed_from_config',
    ],
    '.preview': [
        'run_preview_inference',
        'select_representative_block',
    ],
})
