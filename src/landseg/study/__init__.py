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
Top-level namespace for `landseg.study`.

Exposes baseline execution, model catalog management, baseline-anchored
hyperparameter sweep execution, and `SweepSummary` analysis utilities
via lazy resolution.

Public APIs:
    - `AnchorContext`: Validation-only baseline reference for sweeps.
    - `BaselineCatalog`: Append-only baseline model catalog manager.
    - `BaselineCatalogEntry`: Immutable catalog entry container.
    - `SWEEP_SUMMARY_SCHEMA_ID`: Schema identifier for sweep summaries.
    - `SweepSummary`: Immutable study sweep summary container.
    - `analyze_study`: Load study from storage and persist summary.
    - `apply_trial_params`: Replay preset parameters via `FixedTrial`.
    - `build_sweep_summary`: Assemble validated `SweepSummary` envelope.
    - `compare_entries`: Held-out test-split comparison across entries.
    - `load_sweep_summary`: Read and validate persisted `SweepSummary`.
    - `persist_sweep_artifacts`: Persist summary JSON and trials CSV.
    - `rank_trials`: Load and rank completed trials from a study.
    - `resolve_promoted_baseline_config`: Hydrate baseline from a sweep.
    - `resolve_sweep_anchor`: Hydrate and verify baseline-anchored sweep.
    - `run_baseline`: Execute or resume a multi-seed baseline study.
    - `run_sweep`: Create and execute an Optuna hyperparameter sweep.
    - `summarize_entry_validation`: Pure validation-only summary stats.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'AnchorContext',
    'BaselineCatalog',
    'BaselineCatalogEntry',
    'SWEEP_SUMMARY_SCHEMA_ID',
    'SweepSummary',
    'analyze_study',
    'apply_trial_params',
    'build_sweep_summary',
    'compare_entries',
    'load_sweep_summary',
    'persist_sweep_artifacts',
    'rank_trials',
    'resolve_promoted_baseline_config',
    'resolve_sweep_anchor',
    'run_baseline',
    'run_sweep',
    'summarize_entry_validation',
]


# for static check
if typing.TYPE_CHECKING:
    from .analysis import (
        SWEEP_SUMMARY_SCHEMA_ID,
        SweepSummary,
        analyze_study,
        build_sweep_summary,
        load_sweep_summary,
        persist_sweep_artifacts,
        rank_trials,
    )
    from .baseline import (
        resolve_promoted_baseline_config,
        run_baseline,
    )
    from .catalog import (
        BaselineCatalog,
        BaselineCatalogEntry,
        compare_entries,
        summarize_entry_validation,
    )
    from .sweep import (
        AnchorContext,
        apply_trial_params,
        resolve_sweep_anchor,
        run_sweep,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.analysis': [
        'SWEEP_SUMMARY_SCHEMA_ID',
        'SweepSummary',
        'analyze_study',
        'build_sweep_summary',
        'load_sweep_summary',
        'persist_sweep_artifacts',
        'rank_trials',
    ],
    '.baseline': [
        'resolve_promoted_baseline_config',
        'run_baseline',
    ],
    '.catalog': [
        'BaselineCatalog',
        'BaselineCatalogEntry',
        'compare_entries',
        'summarize_entry_validation',
    ],
    '.sweep': [
        'AnchorContext',
        'apply_trial_params',
        'resolve_sweep_anchor',
        'run_sweep',
    ],
})
