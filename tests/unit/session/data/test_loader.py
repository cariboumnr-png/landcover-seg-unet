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

'''Unit tests for dataloader construction module (loader.py).'''

# pylint: disable=protected-access

# standard imports
import pickle
# third-party imports
import pytest
import torch
# local imports
import landseg.session.data.builder as builder
import landseg.session.data.collate as collate
import landseg.session.data.memory as memory


# ----- `collate.batch` tests
def test_collate_multi_block_labeled():
    '''
    Given: A batch of labeled dataset patch samples.
    When: `collate.batch` is called on the batch.
    Then: Stack image tensors, label tensors, and domain features.
    '''
    sample1 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.ones((128, 128), dtype=torch.long),
        {'dom_1': torch.tensor(10, dtype=torch.long)}
    )
    sample2 = (
        torch.ones((4, 128, 128), dtype=torch.float32) * 2,
        torch.ones((128, 128), dtype=torch.long) * 2,
        {'dom_1': torch.tensor(20, dtype=torch.long)}
    )

    batch = [sample1, sample2]
    xs, ys, doms = collate.batch(batch)

    assert xs.shape == (2, 4, 128, 128)
    assert ys.shape == (2, 128, 128)
    assert torch.equal(doms['dom_1'], torch.tensor([10, 20], dtype=torch.long))


def test_collate_multi_block_unlabeled():
    '''
    Given: A batch of unlabeled patch samples with empty labels.
    When: `collate.batch` is called on the batch.
    Then: Correctly stack image tensors and empty label tensor.
    '''
    sample1 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.empty(0, dtype=torch.long),
        {'dom_1': torch.tensor(10, dtype=torch.long)}
    )
    sample2 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.empty(0, dtype=torch.long),
        {'dom_1': torch.tensor(20, dtype=torch.long)}
    )

    batch = [sample1, sample2]
    xs, ys, doms = collate.batch(batch)

    assert xs.shape == (2, 4, 128, 128)
    assert ys.numel() == 0
    assert torch.equal(doms['dom_1'], torch.tensor([10, 20], dtype=torch.long))


def test_collate_multi_block_inconsistent_y_shape():
    '''
    Given: A batch of labeled samples with mismatched label shapes.
    When: `collate.batch` is called on the batch.
    Then: Raise `ValueError` for inconsistent label shapes.
    '''
    sample1 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.ones((128, 128), dtype=torch.long),
        {}
    )
    sample2 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.ones((64, 64), dtype=torch.long),
        {}
    )

    with pytest.raises(ValueError, match='inconsistent y shapes'):
        _ = collate.batch([sample1, sample2])


def test_collate_multi_block_mixed_labeled_unlabeled():
    '''
    Given: A batch mixing unlabeled and labeled dataset samples.
    When: `collate.batch` is called on the batch.
    Then: Raise `ValueError` for mixed batch composition.
    '''
    sample1 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.empty(0, dtype=torch.long),
        {}
    )
    sample2 = (
        torch.ones((4, 128, 128), dtype=torch.float32),
        torch.ones((128, 128), dtype=torch.long),
        {}
    )

    with pytest.raises(ValueError, match='mixed labeled/unlabeled batch'):
        _ = collate.batch([sample1, sample2])


# ----- `memory.get_memory_strategy` tests
def test_get_memory_stratege_no_ops(dataspecs):
    '''
    Given: Dataset specs with block byte size equal to 0.
    When: `get_memory_strategy` is called.
    Then: Return memory flags configured for full preloading.
    '''
    dataspecs.meta.blk_bytes = 0
    flags = memory.get_memory_strategy(dataspecs)

    assert flags.preload_train is True
    assert flags.cache_train == 0
    assert flags.preload_val is True
    assert flags.cache_val == 0


def test_get_memory_stratege_high_memory(dataspecs):
    '''
    Given: Abundant system RAM relative to dataset size.
    When: `get_memory_strategy` is called with high available bytes.
    Then: Return flags enabling preloading for train and val splits.
    '''
    dataspecs.meta.blk_bytes = 100_000_000 # 100MB per block
    # available RAM: 10GB
    flags = memory.get_memory_strategy(dataspecs, available_bytes=10_000_000_000)

    assert flags.preload_val is True
    assert flags.preload_train is True


def test_get_memory_stratege_low_memory(dataspecs):
    '''
    Given: Constrained system RAM relative to validation split size.
    When: `get_memory_strategy` is called with low available bytes.
    Then: Fall back to streaming cache mode without preloading.
    '''
    dataspecs.meta.blk_bytes = 100_000_000 # 100MB per block
    dataspecs.splits.val = {f'b{i}': f'path{i}' for i in range(7)} # 700MB val bytes
    # available RAM: 1GB (val_bytes 700MB > 0.6 * 1GB)
    flags = memory.get_memory_strategy(dataspecs, available_bytes=1_000_000_000)

    assert flags.preload_val is False
    assert flags.preload_train is False
    assert flags.cache_val > 0
    assert flags.cache_train > 0


# ----- `_generate_preview_context` tests
def test_generate_preview_context_valid():
    '''
    Given: Valid square patch count and test block grid dimensions.
    When: `_generate_preview_context` is called.
    Then: Correctly return `_PreviewContext` dataclass instance.
    '''
    ctx = builder._generate_preview_context(patch_per_blk=4, test_blks_grid=(2, 3))

    assert ctx.patch_per_blk == 4
    assert ctx.patch_per_dim == 2
    assert ctx.block_columns == 2
    assert ctx.patch_grid_shape == (4, 6)


def test_generate_preview_context_non_square():
    '''
    Given: Non-square patch count per block.
    When: `_generate_preview_context` is called.
    Then: Raise `AssertionError`.
    '''
    with pytest.raises(AssertionError, match='patch_per_blk must be square'):
        _ = builder._generate_preview_context(patch_per_blk=5, test_blks_grid=(2, 2))



def test_build_dataloaders_default_mode(dataspecs, session_config):
    '''
    Given: Dataset specs in default mode with valid temp blocks.
    When: `build_dataloaders` is called without logger.
    Then: Return `DataLoaders` with train, val, and test loaders.
    '''
    dataspecs.mode = 'default'

    cfg = session_config.dataloader
    loaders = builder.build_dataloaders(dataspecs, cfg)

    assert loaders.train is not None
    assert loaders.val is not None
    assert loaders.test is not None
    assert loaders.meta.patch_count.train == 4
    assert loaders.meta.patch_count.val == 4
    assert loaders.meta.patch_count.test == 4
    assert loaders.meta.preview_context is not None
    assert loaders.meta.preview_context.patch_per_blk == 4
    assert loaders.meta.preview_context.patch_per_dim == 2
    assert loaders.meta.preview_context.block_columns == 1
    assert loaders.meta.preview_context.patch_grid_shape == (2, 2)


def test_build_dataloaders_default_mode_no_test(dataspecs, session_config):
    '''
    Given: Dataset specs in default mode without test blocks.
    When: `build_dataloaders` is called without logger.
    Then: Return `DataLoaders` with train and val dataloaders.
    '''
    dataspecs.mode = 'default'
    dataspecs.splits.test.clear()

    cfg = session_config.dataloader
    loaders = builder.build_dataloaders(dataspecs, cfg)

    assert loaders.train is not None
    assert loaders.val is not None
    assert loaders.test is None
    assert loaders.meta.patch_count.train == 4
    assert loaders.meta.patch_count.val == 4
    assert loaders.meta.patch_count.test == 0
    assert loaders.meta.preview_context is None


def test_build_dataloaders_val_only_mode(dataspecs, session_config):
    '''
    Given: Dataset specs configured for val_only mode.
    When: `build_dataloaders` is called.
    Then: Return `DataLoaders` with only the validation dataloader.
    '''
    dataspecs.mode = 'val_only'
    dataspecs.splits.train.clear()
    dataspecs.splits.test.clear()

    cfg = session_config.dataloader
    loaders = builder.build_dataloaders(dataspecs, cfg)

    assert loaders.train is None
    assert loaders.val is not None
    assert loaders.test is None
    assert loaders.meta.patch_count.train == 0
    assert loaders.meta.patch_count.val == 4
    assert loaders.meta.patch_count.test == 0
    assert loaders.meta.preview_context is None


def test_build_dataloaders_test_only_mode(dataspecs, session_config):
    '''
    Given: Dataset specs configured for test_only mode.
    When: `build_dataloaders` is called.
    Then: Return `DataLoaders` with only test dataloader populated.
    '''
    dataspecs.mode = 'test_only'
    dataspecs.splits.train.clear()
    dataspecs.splits.val.clear()

    cfg = session_config.dataloader
    loaders = builder.build_dataloaders(dataspecs, cfg)

    assert loaders.train is None
    assert loaders.val is None
    assert loaders.test is not None
    assert loaders.meta.patch_count.train == 0
    assert loaders.meta.patch_count.val == 0
    assert loaders.meta.patch_count.test == 4
    assert loaders.meta.preview_context is not None
    assert loaders.meta.preview_context.patch_per_blk == 4
    assert loaders.meta.preview_context.patch_per_dim == 2
    assert loaders.meta.preview_context.block_columns == 1
    assert loaders.meta.preview_context.patch_grid_shape == (2, 2)


def test_build_dataloaders_seeded_generator_and_workers(
    dataspecs,
    session_config,
):
    '''
    Given: Dataset specs and explicit DataLoader seeds.
    When: Building dataloaders with identical and distinct seeds.
    Then: Attach seeded generator and picklable worker init, yielding
        repeatable batch sequences per seed.
    '''
    cfg = session_config.dataloader
    cfg.batch_size = 1
    loaders_a = builder.build_dataloaders(dataspecs, cfg, seed=42)
    loaders_b = builder.build_dataloaders(dataspecs, cfg, seed=42)
    loaders_c = builder.build_dataloaders(dataspecs, cfg, seed=1)

    assert loaders_a.train is not None
    assert loaders_b.train is not None
    assert loaders_c.train is not None
    assert loaders_a.val is not None
    assert loaders_a.train.generator is not None
    assert loaders_a.val.generator is None
    assert loaders_a.train.worker_init_fn is not None

    restored_fn = pickle.loads(pickle.dumps(loaders_a.train.worker_init_fn))
    restored_fn(0)

    torch.manual_seed(0)
    batches_a = [(x.clone(), y.clone()) for x, y, _ in loaders_a.train]
    torch.manual_seed(0)
    batches_b = [(x.clone(), y.clone()) for x, y, _ in loaders_b.train]
    torch.manual_seed(0)
    batches_c = [(x.clone(), y.clone()) for x, y, _ in loaders_c.train]

    assert len(batches_a) == len(batches_b) == 4
    for (xa, ya), (xb, yb) in zip(batches_a, batches_b):
        assert torch.equal(xa, xb)
        assert torch.equal(ya, yb)
    assert any(
        not torch.equal(xa, xc)
        for (xa, _), (xc, _) in zip(batches_a, batches_c)
    )
