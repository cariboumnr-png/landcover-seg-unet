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

Exposes baseline execution, model catalog management, hyperparameter
sweep execution, and trial ranking entry points via lazy resolution to
keep import order simple and circular-free.

Public APIs:
    - `BaselineCatalog`: Append-only baseline model catalog manager.
    - `BaselineCatalogEntry`: Immutable catalog entry container.
    - `compare_entries`: Held-out test-split comparison across entries.
    - `rank_trials`: Load and rank completed trials from a study.
    - `run_baseline`: Execute or resume a multi-seed baseline study.
    - `run_sweep`: Create and execute an Optuna hyperparameter sweep.
    - `summarize_entry_validation`: Pure validation-only summary stats.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'BaselineCatalog',
    'BaselineCatalogEntry',
    'compare_entries',
    'rank_trials',
    'run_baseline',
    'run_sweep',
    'summarize_entry_validation',
]


# for static check
if typing.TYPE_CHECKING:
    from .analysis import rank_trials
    from .baseline import run_baseline
    from .catalog import (
        BaselineCatalog,
        BaselineCatalogEntry,
        compare_entries,
        summarize_entry_validation,
    )
    from .sweep import run_sweep


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.analysis': ['rank_trials'],
    '.baseline': ['run_baseline'],
    '.catalog': [
        'BaselineCatalog',
        'BaselineCatalogEntry',
        'compare_entries',
        'summarize_entry_validation',
    ],
    '.sweep': ['run_sweep'],
})
