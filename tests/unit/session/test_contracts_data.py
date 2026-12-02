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

'''Boundary unit tests for `landseg.session.contracts` and `data`.'''

# standard imports
import pathlib
import pickle
import types
import typing
# third-party imports
import numpy
import psutil
import pytest
import torch
# local imports
import landseg.core as core
import landseg.session.contracts as session_contracts
import landseg.session.data as session_data
import tests.fixtures.configs as fixture_configs


# ----- `session.contracts` exports & protocols
def test_session_contracts_symbols_exposed():
    '''
    Given: Package facade `landseg.session.contracts`.
    When: Inspecting public contract symbols.
    Then: Expose typing aliases and protocol classes cleanly.
    '''
    assert session_contracts.DatasetItem is not None
    assert session_contracts.TensorDict is not None
    assert session_contracts.PhaseLike is not None
    assert session_contracts.SessionObserverLike is not None


# ----- `build_dataloaders` modes & validation
@pytest.mark.parametrize(
    ('mode', 'clear_splits', 'expected_counts', 'has_preview'),
    [
        ('default', (), (4, 4, 4), True),
        ('default', ('test',), (4, 4, 0), False),
        ('val_only', ('train', 'test'), (0, 4, 0), False),
        ('test_only', ('train', 'val'), (0, 0, 4), True),
    ],
)
def test_build_dataloaders_modes_and_preview_metadata(
    tmp_path: pathlib.Path,
    mode: str,
    clear_splits: tuple[str, ...],
    expected_counts: tuple[int, int, int],
    has_preview: bool,
):
    '''
    Given: Tiny `4x4` disk blocks (`patch_size=2`) and loader modes.
    When: Calling `session_data.build_dataloaders`.
    Then: Build expected active split loaders, patch counts, and preview
        grid geometry.
    '''
    specs = _make_tiny_specs(tmp_path, mode=mode)
    for split in clear_splits:
        getattr(specs.splits, split).clear()

    cfg = _loader_cfg(batch_size=2, patch_size=2)
    loaders = session_data.build_dataloaders(specs, cfg)
    assert isinstance(loaders, session_data.DataLoaders)
    assert (loaders.train is not None) is (expected_counts[0] > 0)
    assert (loaders.val is not None) is (expected_counts[1] > 0)
    assert (loaders.test is not None) is (expected_counts[2] > 0)
    assert (
        loaders.meta.patch_count.train,
        loaders.meta.patch_count.val,
        loaders.meta.patch_count.test,
    ) == expected_counts

    if has_preview:
        prev = loaders.meta.preview_context
        assert prev is not None
        assert prev.patch_per_blk == 4
        assert prev.patch_per_dim == 2
        assert prev.block_columns == 1
        assert prev.patch_grid_shape == (2, 2)
    else:
        assert loaders.meta.preview_context is None


def test_build_dataloaders_invalid_inputs_raise(tmp_path: pathlib.Path):
    '''
    Given: Invalid `DataSpecs.mode` or invalid `block_size`/`patch_size`.
    When: Calling `session_data.build_dataloaders`.
    Then: Raise `ValueError` for unsupported modes and geometry errors.
    '''
    bad_mode = _make_tiny_specs(tmp_path, mode='unknown')
    with pytest.raises(ValueError, match='Invalid build mode'):
        session_data.build_dataloaders(bad_mode, _loader_cfg(1, 2))

    specs = _make_tiny_specs(tmp_path, mode='default')
    with pytest.raises(ValueError, match='Data block size must > '):
        session_data.build_dataloaders(specs, _loader_cfg(1, 8))
    with pytest.raises(ValueError, match='Data block size must be divisible'):
        session_data.build_dataloaders(specs, _loader_cfg(1, 3))


# ----- memory strategy, caching, collation & augmentations
def test_build_dataloaders_memory_preload_and_streaming_eviction(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: Tiny blocks sized with large virtual block bytes vs constrained
        or abundant system RAM.
    When: Building dataloaders and iterating streamed multi-block splits.
    Then: Preload on abundant RAM or stream with bounded LRU eviction on
        low RAM while yielding matching tensors.
    '''
    blk_a = tmp_path / 'blk_a.npz'
    blk_b = tmp_path / 'blk_b.npz'
    _write_block(blk_a, offset=0.0)
    _write_block(blk_b, offset=10.0)

    specs = _make_tiny_specs(tmp_path, mode='val_only', blk_bytes=100_000_000)
    specs.splits.train.clear()
    specs.splits.test.clear()
    specs.splits.val = {f'b{i}': (blk_a if i % 2 == 0 else blk_b) for i in range(7)}
    specs.domains.val = core.Domains.Dom(
        ids_domain={f'b{i}': i + 1 for i in range(7)},
        vec_domain={f'b{i}': [0.1 * i, 0.2] for i in range(7)},
    )

    monkeypatch.setattr(
        psutil,
        'virtual_memory',
        lambda: types.SimpleNamespace(available=10_000_000_000),
    )
    high_loaders = session_data.build_dataloaders(specs, _loader_cfg(2, 2))
    assert high_loaders.val is not None
    high_ds: typing.Any = high_loaders.val.dataset
    assert high_ds.n_preloaded == 7
    assert high_ds.n_cached == 0

    # Low available RAM forces streaming cache (<7 blocks)
    monkeypatch.setattr(
        psutil,
        'virtual_memory',
        lambda: types.SimpleNamespace(available=400_000_000),
    )
    low_loaders = session_data.build_dataloaders(specs, _loader_cfg(2, 2))
    assert low_loaders.val is not None
    low_ds: typing.Any = low_loaders.val.dataset
    assert low_ds.n_preloaded == 0
    assert low_ds.n_cached == 7

    x0, y0, dom0 = low_ds[0]
    assert len(low_ds.data.img) == 1
    x4, _, _ = low_ds[4]
    assert len(low_ds.data.img) == 1
    assert torch.equal(
        x0,
        torch.tensor([[[1.0, 2.0], [5.0, 6.0]]], dtype=torch.float32),
    )
    assert torch.equal(y0, torch.tensor([[[5, 6], [9, 10]]], dtype=torch.long))
    assert torch.equal(
        x4,
        torch.tensor([[[11.0, 12.0], [15.0, 16.0]]], dtype=torch.float32),
    )
    assert torch.equal(dom0['ids'], torch.tensor(1, dtype=torch.long))

    with pytest.raises(IndexError, match='out of range'):
        _ = low_ds[999]


@pytest.mark.parametrize(
    ('h_rand', 'v_rand', 'expected_patch'),
    [
        (0.9, 0.9, [[1.0, 2.0], [5.0, 6.0]]),
        (0.1, 0.9, [[2.0, 1.0], [6.0, 5.0]]),
        (0.9, 0.1, [[5.0, 6.0], [1.0, 2.0]]),
        (0.1, 0.1, [[6.0, 5.0], [2.0, 1.0]]),
    ],
)
def test_train_loader_flip_augmentations(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    h_rand: float,
    v_rand: float,
    expected_patch: list[list[float]],
):
    '''
    Given: A labeled train block (`aug_flip=True`) and scripted RNG.
    When: Iterating dataloader samples under flip probabilities.
    Then: Flip image and label pairs identically across both axes.
    '''
    specs = _make_tiny_specs(tmp_path, mode='default')
    loaders = session_data.build_dataloaders(specs, _loader_cfg(1, 2))
    assert loaders.train is not None
    train_ds: typing.Any = loaders.train.dataset

    vals = iter([torch.tensor(h_rand), torch.tensor(v_rand)])
    monkeypatch.setattr('torch.rand', lambda _shape: next(vals))
    x, y, _ = train_ds[0]
    assert torch.equal(x[0], torch.tensor(expected_patch, dtype=torch.float32))
    assert torch.equal(y[0], torch.tensor(expected_patch, dtype=torch.long) + 4)


def test_unlabeled_test_loader_collation(tmp_path: pathlib.Path):
    '''
    Given: An unlabeled `.npz` block with placeholder 1D label array.
    When: Building a `test_only` loader and fetching a batch.
    Then: Stack image and domain tensors while yielding empty label batch.
    '''
    unlbl = tmp_path / 'unlbl.npz'
    numpy.savez(
        unlbl,
        image=numpy.arange(1, 17, dtype=numpy.float32).reshape(1, 4, 4),
        label=numpy.array([1]),
    )
    unlbl_specs = _make_tiny_specs(tmp_path, mode='test_only')
    unlbl_specs.splits.train.clear()
    unlbl_specs.splits.val.clear()
    unlbl_specs.splits.test = {'unlbl': unlbl}
    unlbl_specs.domains.test = core.Domains.Dom(
        ids_domain={'unlbl': 3},
        vec_domain={'unlbl': [0.5, 0.6]},
    )
    test_loaders = session_data.build_dataloaders(unlbl_specs, _loader_cfg(2, 2))
    assert test_loaders.test is not None
    xs, ys, doms = next(iter(test_loaders.test))
    assert xs.shape == (2, 1, 2, 2)
    assert ys.numel() == 0
    assert torch.equal(doms['ids'], torch.tensor([3, 3], dtype=torch.long))


def test_build_dataloaders_seeded_generator_and_picklable_workers(
    tmp_path: pathlib.Path,
):
    '''
    Given: Identical and distinct seeds passed to `build_dataloaders`.
    When: Building train/val loaders and iterating batches.
    Then: Produce picklable `worker_init_fn` and identical batch sequences
        for matching seeds vs distinct order across seeds.
    '''
    specs = _make_tiny_specs(tmp_path, mode='default')
    cfg = _loader_cfg(batch_size=1, patch_size=2)
    loaders_a = session_data.build_dataloaders(specs, cfg, seed=42)
    loaders_b = session_data.build_dataloaders(specs, cfg, seed=42)
    loaders_c = session_data.build_dataloaders(specs, cfg, seed=1)

    assert loaders_a.train is not None and loaders_b.train is not None
    assert loaders_c.train is not None and loaders_a.val is not None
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

    assert len(batches_a) == 4
    for (xa, ya), (xb, yb) in zip(batches_a, batches_b):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    assert any(
        not torch.equal(xa, xc)
        for (xa, _), (xc, _) in zip(batches_a, batches_c)
    )


# ----- private helpers
def _loader_cfg(batch_size: int, patch_size: int) -> session_data.DataLoaderConfig:
    '''Create a minimal dataloader config conforming to `DataLoaderConfig`.'''
    cfg = fixture_configs.make_root_config().session.dataloader
    cfg.batch_size = batch_size
    cfg.patch_size = patch_size
    return typing.cast(session_data.DataLoaderConfig, cfg)


def _write_block(fpath: pathlib.Path, *, offset: float = 0.0) -> None:
    '''Write a deterministic 4x4 single-channel image+label `.npz` block.'''
    img = (numpy.arange(1, 17, dtype=numpy.float32) + offset).reshape(1, 4, 4)
    lbl = numpy.arange(5, 21, dtype=numpy.int64).reshape(1, 4, 4)
    numpy.savez(fpath, image=img, label=lbl)


def _make_tiny_specs(
    tmp_path: pathlib.Path,
    *,
    mode: str,
    blk_bytes: int = 0,
) -> core.DataSpecs:
    '''Build tiny 4x4 `DataSpecs` backed by real `.npz` block archives.'''
    blk = tmp_path / 'block.npz'
    if not blk.exists():
        _write_block(blk)
    return core.DataSpecs(
        name='tiny',
        mode=mode,  # type: ignore[arg-type]
        meta=core.Meta(
            blk_bytes=blk_bytes,
            test_blks_grid=(1, 1),
            label_color_map=None,
            image_specs=core.Meta.Image(
                height_width=4,
                array_key='image',
                band_map={'b0': 0},
            ),
            label_specs=core.Meta.Label(ignore_index=255, array_key='label'),
        ),
        heads=core.Heads(
            class_counts={'h1': [1, 1]},
            logits_adjust={'h1': [0.1, 0.2]},
            head_parent={'h1': None},
            head_parent_cls={'h1': None},
        ),
        splits=core.Splits(
            train={'blk': blk},
            val={'blk': blk},
            test={'blk': blk},
        ),
        domains=core.Domains(
            train=core.Domains.Dom(
                ids_domain={'blk': 1},
                vec_domain={'blk': [0.1, 0.2]},
            ),
            val=core.Domains.Dom(
                ids_domain={'blk': 2},
                vec_domain={'blk': [0.3, 0.4]},
            ),
            test=core.Domains.Dom(
                ids_domain={'blk': 3},
                vec_domain={'blk': [0.5, 0.6]},
            ),
            ids_num=3,
            vec_dim=2,
        ),
    )
