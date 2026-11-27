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

'''Unit tests for deterministic runtime seeding and DataLoader RNG.'''

# standard imports
import pickle
import random
# third-party imports
import numpy
import pytest
import torch
import torch.utils.data
# local imports
import landseg.runtime.seeding as seeding


def test_seed_everything_repeats_across_rng_backends():
    '''
    Given: A fixed non-negative integer seed.
    When: Calling `seed_everything` twice before sampling RNGs.
    Then: Produce identical Python, NumPy, and PyTorch outputs, while a
        different seed diverges.
    '''
    seeding.seed_everything(123)
    seq_a = (
        [random.random() for _ in range(3)],
        numpy.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )

    seeding.seed_everything(123)
    seq_b = (
        [random.random() for _ in range(3)],
        numpy.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )

    seeding.seed_everything(456)
    seq_c = (
        [random.random() for _ in range(3)],
        numpy.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )

    assert seq_a == seq_b
    assert seq_a != seq_c


def test_seed_everything_toggles_deterministic_algorithms():
    '''
    Given: Deterministic mode enabled and then disabled.
    When: Calling `seed_everything` with `deterministic=True` and
        `False`.
    Then: Toggle PyTorch deterministic algorithm state accordingly.
    '''
    try:
        seeding.seed_everything(7, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled() is True

        seeding.seed_everything(7, deterministic=False)
        assert torch.are_deterministic_algorithms_enabled() is False
    finally:
        torch.use_deterministic_algorithms(False)


def test_make_dataloader_generator_produces_reproducible_shuffling():
    '''
    Given: Two PyTorch `DataLoader` instances using seeded generators.
    When: Iterating shuffled batches for identical and distinct seeds.
    Then: Match batch order for equal seeds and differ across seeds.
    '''
    dataset = torch.utils.data.TensorDataset(torch.arange(12))
    loader_a = torch.utils.data.DataLoader(
        dataset,
        batch_size=3,
        shuffle=True,
        generator=seeding.make_dataloader_generator(99),
    )
    loader_b = torch.utils.data.DataLoader(
        dataset,
        batch_size=3,
        shuffle=True,
        generator=seeding.make_dataloader_generator(99),
    )
    loader_c = torch.utils.data.DataLoader(
        dataset,
        batch_size=3,
        shuffle=True,
        generator=seeding.make_dataloader_generator(100),
    )

    batches_a = [b[0].tolist() for b in loader_a]
    batches_b = [b[0].tolist() for b in loader_b]
    batches_c = [b[0].tolist() for b in loader_c]

    assert batches_a == batches_b
    assert batches_a != batches_c


def test_make_worker_init_fn_is_picklable_and_worker_scoped():
    '''
    Given: A `worker_init_fn` built via `make_worker_init_fn`.
    When: Round-tripping through pickle and invoking per worker ID.
    Then: Seed each worker deterministically and differently per ID.
    '''
    init_fn = seeding.make_worker_init_fn(2026)
    restored = pickle.loads(pickle.dumps(init_fn))

    def _sample() -> tuple[float, float, float]:
        return (
            random.random(),
            float(numpy.random.rand()),
            float(torch.rand(())),
        )

    restored(0)
    w0_first = _sample()

    restored(0)
    w0_second = _sample()

    restored(1)
    w1_first = _sample()

    assert w0_first == w0_second
    assert w0_first != w1_first


@pytest.mark.parametrize('bad_seed', [-1, True, False, '42', 1.5])
def test_seeding_rejects_invalid_seeds(bad_seed):
    '''
    Given: Non-integer, boolean, or negative seed values.
    When: Invoking seeding factories.
    Then: Raise `ValueError`.
    '''
    with pytest.raises(ValueError, match='non-negative integer'):
        seeding.seed_everything(bad_seed)
    with pytest.raises(ValueError, match='non-negative integer'):
        seeding.make_dataloader_generator(bad_seed)
    with pytest.raises(ValueError, match='non-negative integer'):
        seeding.make_worker_init_fn(bad_seed)
