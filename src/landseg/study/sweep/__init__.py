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
Top-level namespace for `landseg.study.sweep`.

Exposes hyperparameter sweep execution, baseline anchor hydration,
objective construction, and trial mutation APIs via lazy resolution.

Public APIs:
    - `AnchorContext`: Validation-only baseline reference for sweeps.
    - `TrialMutator`: Applies sampled hyperparameters to `RootConfig`.
    - `apply_trial_params`: Replay preset parameters via `FixedTrial`.
    - `make_objective`: Build an Optuna objective from a base runner.
    - `resolve_sweep_anchor`: Hydrate and verify baseline-anchored sweep.
    - `run_sweep`: Create and execute an Optuna hyperparameter sweep.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'AnchorContext',
    'TrialMutator',
    'apply_trial_params',
    'make_objective',
    'resolve_sweep_anchor',
    'run_sweep',
]


# for static check
if typing.TYPE_CHECKING:
    from .anchor import (
        AnchorContext,
        apply_trial_params,
        resolve_sweep_anchor,
    )
    from .mutator import TrialMutator
    from .objectives import make_objective
    from .optimize import run_sweep


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.anchor': [
        'AnchorContext',
        'apply_trial_params',
        'resolve_sweep_anchor',
    ],
    '.mutator': ['TrialMutator'],
    '.objectives': ['make_objective'],
    '.optimize': ['run_sweep'],
})
