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
Top-level namespace for `landseg.study.catalog`.

Public APIs:
    - `BaselineCatalog`: Append-only manager for catalog entries/index.
    - `BaselineCatalogEntry`: Validated catalog entry dataclass.
    - `CatalogSeedRun`: Per-seed run provenance and evaluation summary.
    - `ENTRY_SCHEMA_ID`: Versioned schema identifier for entries.
    - `INDEX_SCHEMA_ID`: Versioned schema identifier for summary index.
    - `SelectionCandidate`: Validation-only input for seed selection.
    - `select_representative`: Pure validation-only policy selector.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'BaselineCatalog',
    'BaselineCatalogEntry',
    'CatalogSeedRun',
    'ENTRY_SCHEMA_ID',
    'INDEX_SCHEMA_ID',
    'SelectionCandidate',
    'select_representative',
]


# for static check
if typing.TYPE_CHECKING:
    from .catalog import (
        BaselineCatalog,
        SelectionCandidate,
        select_representative,
    )
    from .schema import (
        BaselineCatalogEntry,
        CatalogSeedRun,
        ENTRY_SCHEMA_ID,
        INDEX_SCHEMA_ID,
    )


__getattr__, __dir__ = _lazy.attach(__name__, {
    '.catalog': [
        'BaselineCatalog',
        'SelectionCandidate',
        'select_representative',
    ],
    '.schema': [
        'BaselineCatalogEntry',
        'CatalogSeedRun',
        'ENTRY_SCHEMA_ID',
        'INDEX_SCHEMA_ID',
    ],
})
