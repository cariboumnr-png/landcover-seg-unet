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
Baseline study execution package (`landseg.study.baseline`).

Public APIs:
    - `EvaluatorBuilder`: Callable evaluating a final checkpoint.
    - `RunnerBuilder`: Callable executing one seeded training session.
    - `resolve_promoted_baseline_config`: Hydrate baseline from a sweep.
    - `run_baseline`: Execute or resume a multi-seed baseline study.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'EvaluatorBuilder',
    'RunnerBuilder',
    'resolve_promoted_baseline_config',
    'run_baseline',
]


# for static check
if typing.TYPE_CHECKING:
    from .promote import resolve_promoted_baseline_config
    from .runner import (
        EvaluatorBuilder,
        RunnerBuilder,
        run_baseline,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.promote': ['resolve_promoted_baseline_config'],
    '.runner': [
        'EvaluatorBuilder',
        'RunnerBuilder',
        'run_baseline',
    ],
})
