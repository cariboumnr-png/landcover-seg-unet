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
Deterministic seeding and DataLoader RNG utilities.

Centralizes random number generator seeding across Python `random`,
NumPy, PyTorch CPU/CUDA, and PyTorch `DataLoader` generators and
worker initialization hooks.

Public APIs:
    - `make_dataloader_generator`: Build a seeded PyTorch `Generator`.
    - `make_worker_init_fn`: Build a picklable DataLoader worker seeder.
    - `seed_everything`: Seed Python, NumPy, and PyTorch RNG state.
'''

# standard imports
import functools
import os
import random
import typing
# third-party imports
import numpy
import torch


# ----- private constants
_UINT32_MOD = 2 ** 32


# ----- public functions
def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    '''
    Seed Python, NumPy, and PyTorch random number generators.

    Sets global RNG state for `random`, `numpy.random`, `torch`, and
    all CUDA devices when available, and configures PyTorch
    deterministic algorithms when requested. GPU determinism may depend
    on workspace settings such as `CUBLAS_WORKSPACE_CONFIG` and is not
    guaranteed for every CUDA kernel.

    Args:
        seed:
            Non-negative integer seed value.
        deterministic:
            Whether to enable PyTorch deterministic algorithms and
            cuDNN deterministic execution mode.

    Raises:
        ValueError:
            If `seed` is not a non-negative integer.
    '''
    validated = _validate_seed(seed)
    random.seed(validated)
    numpy.random.seed(validated % _UINT32_MOD)
    torch.manual_seed(validated)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(validated)

    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(deterministic)
    cudnn = getattr(torch.backends, 'cudnn', None)
    if cudnn is not None:
        cudnn.deterministic = deterministic
        if deterministic:
            cudnn.benchmark = False


def make_dataloader_generator(seed: int) -> torch.Generator:
    '''
    Create an isolated `torch.Generator` seeded for `DataLoader`.

    Args:
        seed:
            Non-negative integer seed value.

    Returns:
        torch.Generator:
            Seeded PyTorch generator instance for batch shuffling.

    Raises:
        ValueError:
            If `seed` is not a non-negative integer.
    '''
    validated = _validate_seed(seed)
    generator = torch.Generator()
    generator.manual_seed(validated)
    return generator


def make_worker_init_fn(seed: int) -> typing.Callable[[int], None]:
    '''
    Create a picklable `DataLoader` `worker_init_fn` from `seed`.

    Each worker derives a distinct deterministic seed from
    `(seed + worker_id) % 2**32` across Python `random`, NumPy, and
    PyTorch.

    Args:
        seed:
            Non-negative base integer seed value.

    Returns:
        typing.Callable[[int], None]:
            Picklable worker initialization callback accepting
            `worker_id`.

    Raises:
        ValueError:
            If `seed` is not a non-negative integer.
    '''
    validated = _validate_seed(seed)
    return functools.partial(_init_worker_rng, base_seed=validated)


# ----- private helpers
def _validate_seed(seed: int) -> int:
    '''Validate that `seed` is a non-negative integer (not `bool`).'''
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(
            f'Seed must be a non-negative integer, got {seed!r}'
        )
    return seed


def _init_worker_rng(worker_id: int, *, base_seed: int) -> None:
    '''Seed per-worker Python, NumPy, and PyTorch RNG state.'''
    worker_seed = (base_seed + worker_id) % _UINT32_MOD
    random.seed(worker_seed)
    numpy.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
