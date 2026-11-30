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
Top-level namespace for `landseg.study.analysis`.

Exposes post-hoc Optuna study analysis and `SweepSummary` envelope
utilities via lazy resolution.

Public APIs:
    - `SWEEP_SUMMARY_SCHEMA_ID`: Schema identifier for sweep summaries.
    - `SweepSummary`: Immutable study sweep summary container.
    - `analyze_study`: Load study from storage and persist summary.
    - `build_sweep_summary`: Assemble validated `SweepSummary` envelope.
    - `load_sweep_summary`: Read and validate persisted `SweepSummary`.
    - `persist_sweep_artifacts`: Persist summary JSON and trials CSV.
    - `rank_study_trials`: Rank completed trials on a loaded study.
    - `rank_trials`: Load and rank completed trials from storage.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'SWEEP_SUMMARY_SCHEMA_ID',
    'SweepSummary',
    'analyze_study',
    'build_sweep_summary',
    'load_sweep_summary',
    'persist_sweep_artifacts',
    'rank_study_trials',
    'rank_trials',
]


# for static check
if typing.TYPE_CHECKING:
    from .summary import (
        SWEEP_SUMMARY_SCHEMA_ID,
        SweepSummary,
        analyze_study,
        build_sweep_summary,
        load_sweep_summary,
        persist_sweep_artifacts,
    )
    from .trials import (
        rank_study_trials,
        rank_trials,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.summary': [
        'SWEEP_SUMMARY_SCHEMA_ID',
        'SweepSummary',
        'analyze_study',
        'build_sweep_summary',
        'load_sweep_summary',
        'persist_sweep_artifacts',
    ],
    '.trials': [
        'rank_study_trials',
        'rank_trials',
    ],
})
