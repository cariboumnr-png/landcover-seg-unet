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
Top-level namespace for `landseg.runtime`.

Provides environment detection, hardware capability resolution,
concurrency orchestration, deterministic seeding, logging, and notebook
abstractions.

Public APIs:
    - `CORE_N`: Default worker count resolved from environment or CPU.
    - `Logger`: Manages file and console logging handlers.
    - `MissingRequiredInputError`: Error for missing notebook inputs.
    - `NotebookWidgets`: Ergonomic widget wrapper across runtimes.
    - `ParallelExecutor`: Configurable process and thread task executor.
    - `collect_environment_info`: Gather compute and precision metadata.
    - `get_cluster_id`: Probe active compute cluster identifier.
    - `get_dbutils`: Locate active dbutils instance.
    - `get_default_worker_count`: Resolve default worker parallelism.
    - `get_device_name`: Query human-readable name of execution device.
    - `get_git_commit`: Retrieve git commit SHA of active repository.
    - `get_runtime_version`: Probe Databricks runtime version.
    - `is_cpu_bf16_supported`: Probe whether CPU supports hardware BF16.
    - `is_databricks`: Probe whether runtime is inside Databricks.
    - `is_git_dirty`: Probe whether active git tree has changes.
    - `is_notebook`: Probe whether code executes in notebook shell.
    - `make_dataloader_generator`: Build a seeded PyTorch `Generator`.
    - `make_worker_init_fn`: Build a picklable DataLoader worker seeder.
    - `require_widget`: Enforce and validate required notebook widgets.
    - `resolve_amp_dtype`: Resolve safe autocast dtype for device.
    - `resolve_device`: Resolve hardware execution target string.
    - `safe_training_session`: Interruption-safe training context.
    - `seed_everything`: Seed Python, NumPy, and PyTorch RNG state.
    - `validator`: Parameter and directory validation routines.
'''

# standard imports
import typing
# local imports
import landseg._lazy as _lazy

__all__ = [
    'CORE_N',
    'Logger',
    'MissingRequiredInputError',
    'NotebookWidgets',
    'ParallelExecutor',
    'collect_environment_info',
    'get_cluster_id',
    'get_dbutils',
    'get_default_worker_count',
    'get_device_name',
    'get_git_commit',
    'get_runtime_version',
    'is_cpu_bf16_supported',
    'is_databricks',
    'is_git_dirty',
    'is_notebook',
    'make_dataloader_generator',
    'make_worker_init_fn',
    'require_widget',
    'resolve_amp_dtype',
    'resolve_device',
    'safe_training_session',
    'seed_everything',
    'validator',
]


# for static check
if typing.TYPE_CHECKING:
    from . import validator
    from .concurrency import (
        CORE_N,
        ParallelExecutor,
        get_default_worker_count,
    )
    from .hardware import (
        collect_environment_info,
        get_device_name,
        is_cpu_bf16_supported,
        resolve_amp_dtype,
        resolve_device,
    )
    from .interactive import (
        MissingRequiredInputError,
        NotebookWidgets,
        require_widget,
        safe_training_session,
    )
    from .logger import Logger
    from .platform import (
        get_cluster_id,
        get_dbutils,
        get_git_commit,
        get_runtime_version,
        is_databricks,
        is_git_dirty,
        is_notebook,
    )
    from .seeding import (
        make_dataloader_generator,
        make_worker_init_fn,
        seed_everything,
    )


__getattr__, __dir__ = _lazy.attach(
    __name__,
    {
        '.concurrency': [
            'CORE_N',
            'ParallelExecutor',
            'get_default_worker_count',
        ],
        '.hardware': [
            'collect_environment_info',
            'get_device_name',
            'is_cpu_bf16_supported',
            'resolve_amp_dtype',
            'resolve_device',
        ],
        '.interactive': [
            'MissingRequiredInputError',
            'NotebookWidgets',
            'require_widget',
            'safe_training_session',
        ],
        '.logger': ['Logger'],
        '.platform': [
            'get_cluster_id',
            'get_dbutils',
            'get_git_commit',
            'get_runtime_version',
            'is_databricks',
            'is_git_dirty',
            'is_notebook',
        ],
        '.seeding': [
            'make_dataloader_generator',
            'make_worker_init_fn',
            'seed_everything',
        ],
    },
    submodules=['validator'],
)
