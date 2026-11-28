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
Dataset utilities for block-tiling segmentation with optional domains.

This module converts square block `.npz` files into fixed-size patch
samples `(x, y, dom)` suitable for training and evaluation.

Key concepts:
    - Block tiling: Each `block_size x block_size` block is split into
      uniform `patch_size x patch_size` patches in scanline order.
    - Preload mode (`preload=True`): Eagerly loads and patchifies all
      blocks into RAM for small static datasets.
    - Streaming mode (`preload=False`): Lazily maps global indices to
      `(block_idx, patch_idx)` using a bounded LRU block cache.
    - Domain features: Optional per-block mappings attach categorical
      IDs or continuous vectors to each patch sample.

Public APIs:
    - `BlockDatasetConfig`: Configuration for block tiling and domains.
    - `MultiBlockDataset`: Dataset over `.npz` blocks yielding patches.
'''

# standard imports
from __future__ import annotations
import collections
import dataclasses
import pathlib
# third-party imports
import numpy
import torch
import torch.utils.data
import torchvision.transforms.functional
# local imports
import landseg.session.contracts as contracts


# ----- public dataclasses
@dataclasses.dataclass
class BlockDatasetConfig:
    '''
    Configure block patch extraction and optional domain features.

    The configuration defines how square image blocks are partitioned
    into uniformly sized patches, identifies the image and label arrays
    stored in each block `.npz` file, and optionally supplies per-block
    domain metadata to be attached to every returned sample.

    Attributes:
        block_size:
            Side length (pixels) of each square data block.
        patch_size:
            Side length (pixels) of each square patch.
        image_key:
            Name of the image array in each `.npz` file.
        label_key:
            Name of the label array in each `.npz` file.
        ids_domain:
            Mapping from block name to categorical domain ID.
        vec_domain:
            Mapping from block name to continuous domain vector.

    Raises:
        ValueError:
            If `block_size` is smaller than `patch_size`, or if
            `block_size` is not evenly divisible by `patch_size`.
    '''
    block_size: int
    patch_size: int
    image_key: str
    label_key: str
    ids_domain: dict[str, int] | None = None
    vec_domain: dict[str, list[float]] | None = None

    def __post_init__(self):
        if self.block_size < self.patch_size:
            raise ValueError('Data block size must > dataset patch size')

        if self.block_size % self.patch_size != 0:
            raise ValueError('Data block size must be divisible by patch size')

    @property
    def patch_per_dim(self) -> int:
        '''Return the number of patches along each spatial dimension.'''
        return int(self.block_size // self.patch_size)

    @property
    def patch_per_blk(self) -> int:
        '''Return total number of patches extracted from one block.'''
        return self.patch_per_dim ** 2


# ----- private dataclasses
@dataclasses.dataclass
class _MultiBlockData:
    '''Small container for multiblock data.'''
    img: numpy.ndarray | _CacheDict = dataclasses.field(init=False)
    lbl: numpy.ndarray | _CacheDict = dataclasses.field(init=False)
    dom: list[contracts.TensorDict] | _CacheDict = dataclasses.field(init=False)


# ----- public classes
class MultiBlockDataset(torch.utils.data.Dataset):
    '''
    Unified dataset over block `.npz` files yielding patches.

    This dataset abstracts a set of block files and yields fixed-size
    patches `(x, y, dom)` for training segmentation models.

    Operating modes:
        - `preload=True`: Eagerly load, patchify, and concatenate all
          blocks into RAM for direct array indexing.
        - `preload=False`: Map global index to `(block_idx, patch_idx)`
          and load patchified blocks on demand via an LRU-like cache.

    Optional `ids_domain` and `vec_domain` maps in `BlockDatasetConfig`
    are consulted per block; integer values convert to `torch.long` and
    float lists convert to `torch.float32`.
    '''

    def __init__(
        self,
        block_src: dict[str, pathlib.Path],
        config: BlockDatasetConfig,
        *,
        augment_flip: bool = False,
        preload: bool = False,
        blk_cache_num: int = 16
    ):
        '''
        Initialize the dataset over multiple data blocks (`.npz` files).

        Args:
            block_src:
                Mapping of block name to `.npz` path.
            config:
                Dataset tiling and domain configuration.
            augment_flip:
                Apply random horizontal/vertical flips when labels are
                present.
            preload:
                If True, eagerly load all blocks into memory.
            blk_cache_num:
                Maximum number of streamed blocks to retain in cache.
        '''
        super().__init__()

        self.blk_src = block_src
        self.cfg = config
        self._preload = preload
        self._aug_flip = augment_flip

        self.data = _MultiBlockData()
        self._counter: tuple[int, int] = (0, 0)

        if self._preload: # load all files into one dataset
            _imgs: list[numpy.ndarray] = []
            _lbls: list[numpy.ndarray] = []
            self.data.dom = []
            # no progress bar if logger is silent
            for blk_name, blk_fpath in self.blk_src.items():
                blk_data = _BlockDataset(
                    blk_fpath,
                    config,
                    self._get_domain(blk_name),
                    augment_flip=self._aug_flip
                )
                _imgs.append(blk_data.imgs)
                _lbls.append(blk_data.lbls)
                self.data.dom.extend([blk_data.domain] * config.patch_per_blk)
            # concatenate
            self.data.img = numpy.concatenate(_imgs, axis=0)
            self.data.lbl = numpy.concatenate(_lbls, axis=0)
            self._counter = len(self.blk_src), 0

        else: # otherwise streaming
            # streaming caches for blocks
            self.data.img = _CacheDict(maxsize=blk_cache_num)
            self.data.lbl = _CacheDict(maxsize=blk_cache_num)
            self.data.dom = _CacheDict(maxsize=blk_cache_num)
            self._counter = 0, len(self.blk_src)

    def __len__(self):
        return len(self.blk_src) * self.cfg.patch_per_blk

    def __getitem__(self, idx: int) -> contracts.DatasetItem:
        '''
        Fetch patch image, label, and domain tensors at `idx`.

        Args:
            idx:
                Global zero-based patch index across all blocks.

        Returns:
            contracts.DatasetItem:
                Tuple `(x, y, dom)` for the requested patch.
        '''
        if self._preload:
            x = self.data.img[idx].astype(numpy.float32)  # [C, ps, ps]
            if (
                isinstance(self.data.lbl, numpy.ndarray) and
                self.data.lbl.ndim == 1
            ):
                y = numpy.array([1])
            else:
                y = self.data.lbl[idx].astype(numpy.int64)  # [ps, ps]
            dom = self.data.dom[idx] # dict[str, tensor]
            dom = {k: v.clone() for k, v in dom.items()} # new - no shared refs
        else:
            blk_idx, pch_idx = self._global_to_local(idx)
            self._load_block_to_cache(blk_idx)
            x = self.data.img[blk_idx][pch_idx]
            if (
                isinstance(self.data.lbl[blk_idx], numpy.ndarray) and
                self.data.lbl[blk_idx].ndim == 1
            ):
                y = numpy.array([1])
            else:
                y = self.data.lbl[blk_idx][pch_idx].astype(
                    numpy.int64
                )  # [ps, ps]
            dom = self.data.dom[blk_idx] # domain at is batch-level
            dom = {k: v.clone() for k, v in dom.items()} # new - no shared refs
        x_tensor = torch.from_numpy(x)
        # in case y is a placeholder
        if y.ndim != 1:
            y_tensor = torch.from_numpy(y).long()
            if self._aug_flip:
                x_tensor, y_tensor = _maybe_flip(x_tensor, y_tensor)
        else:
            y_tensor = torch.empty(0, dtype=torch.long)
        return x_tensor, y_tensor, dom

    @property
    def n_preloaded(self) -> int:
        '''Return number of blocks pre-loaded into RAM.'''
        return self._counter[0]

    @property
    def n_cached(self) -> int:
        '''Return number of blocks cached in RAM.'''
        return self._counter[1]

    def _global_to_local(self, idx: int) -> tuple[int, int]:
        '''Map global patch to block/patch indices (uniform blocks).'''
        blk_idx = idx // self.cfg.patch_per_blk
        pch_idx = idx % self.cfg.patch_per_blk
        return int(blk_idx), int(pch_idx)

    def _load_block_to_cache(self, blk_idx: int) -> None:
        '''Load a block into streaming caches if not already present.'''
        # skip loading if block already in the cache
        if blk_idx in self.data.img:
            return
        # otherwise proceed
        # find blk name by block idx
        blk_name = list(self.blk_src.keys())[blk_idx]
        blk_data = _BlockDataset(
            self.blk_src[blk_name],
            self.cfg,
            self._get_domain(blk_name),
            augment_flip=self._aug_flip
        )
        self.data.img[blk_idx] = blk_data.imgs.astype(numpy.float32)
        self.data.lbl[blk_idx] = blk_data.lbls.astype(numpy.int64)
        self.data.dom[blk_idx] = blk_data.domain

    def _get_domain(self, name: str) -> dict[str, int | list[float] | None]:
        '''Retrieve the per-block domain dict if available.'''
        ids: int | None = None
        vec: list[float] | None = None
        if self.cfg.ids_domain:
            ids = self.cfg.ids_domain[name]
        if self.cfg.vec_domain:
            vec = self.cfg.vec_domain[name]
        return {'ids': ids, 'vec': vec}


# ----- private classes
class _BlockDataset(torch.utils.data.Dataset):
    '''
    Prepare per-patch `(x, y, dom)` samples from a single data block.

    This internal dataset:
        1. Loads a block from `.npz` (expects indexed arrays).
        2. Patchifies the image and label into `(P, C, ps, ps)` and
           `(P, ps, ps)`.
        3. Converts provided per-block domain features into tensors
           (`int` to `long`, `list[float]` to `float32`) and attaches
           the resulting dictionary to each returned patch.
        4. Optionally applies synchronized random horizontal and
           vertical flips to both image and label (domain unchanged).

    Attributes:
        config: Tiling and augmentation configuration.
        domain: Per-block domain dict converted to tensors.
        imgs: Patchified image array of shape `(P, C, ps, ps)`.
        lbls: Patchified label array of shape `(P, ps, ps)`.
    '''

    def __init__(
        self,
        fpath: pathlib.Path,
        config: BlockDatasetConfig,
        domains: dict[str, int | list[float] | None],
        *,
        augment_flip: bool = False
    ):
        '''
        Initialize the per-block dataset and patchify arrays.

        Args:
            fpath:
                Path to the block `.npz` file.
            config:
                Block tiling and array key configuration.
            domains:
                Per-block domain values keyed by `'ids'` and `'vec'`.
            augment_flip:
                Whether to apply random spatial flips to labeled items.

        Raises:
            ValueError:
                If patch extraction fails due to shape mismatch.
        '''
        super().__init__()

        # process args
        self.config = config
        self.domain: dict[str, torch.Tensor] = {}
        self.augment_flip = augment_flip

        # load data directly from npz
        loaded = numpy.load(fpath, allow_pickle=True)
        assert config.image_key in loaded and config.label_key in loaded
        try:
            self.imgs = self._get_patches(loaded[config.image_key])
            self.lbls = self._get_patches(loaded[config.label_key])
        except ValueError as err:
            raise ValueError(f'Bad patch at {fpath}') from err

        # parse domain if provided
        for key, dom in domains.items():
            if isinstance(dom, int):
                self.domain[key] = torch.tensor(dom, dtype=torch.long)
            elif isinstance(dom, list):
                self.domain[key] = torch.tensor(dom, dtype=torch.float32)

    def __len__(self) -> int:
        return self.config.patch_per_blk

    def __getitem__(self, idx: int) -> contracts.DatasetItem:
        '''
        Fetch one patch image, label, and domain dictionary.

        Args:
            idx:
                Local patch index within the block.

        Returns:
            contracts.DatasetItem:
                Tuple `(x, y, domain)` for the requested patch.

        Raises:
            IndexError:
                If `idx` is outside `[0, patch_per_blk)`.
        '''
        if not idx in range(self.config.patch_per_blk):
            raise IndexError(f'Invalid patch idx: {idx}') # sanity check

        # image should always be valid
        x = torch.from_numpy(self.imgs[idx].astype(numpy.float32))

        # if label is a placeholder array
        if self.lbls.ndim == 1 and self.lbls.shape == (1,):
            y = torch.empty(0, dtype=torch.long)  # passive placeholder
        else:
            y = torch.from_numpy(self.lbls[idx].astype(numpy.int64))
            # augment only when both image and label are present
            if self.augment_flip:
                x, y = _maybe_flip(x, y)
        return x, y, self.domain

    def _get_patches(self, arr: numpy.ndarray) -> numpy.ndarray:
        '''Patchify a square block into configured patches.'''
        # placeholder label array for image-only data
        # see geopipe ingest data_blocks
        if arr.ndim == 1 and arr.shape == (1,):
            return arr  # keep as-is to signal 'no labels'

        # e.g., arr.shape = [C, 256, 256] ps = 128
        # top row to bottom, within each row left to right
        c, h, w = arr.shape # [C, H, W]
        assert h == w == self.config.block_size # sanity check
        pn = self.config.patch_per_dim # e.g., 2 per dim
        ps = self.config.patch_size # 128
        arr = arr.reshape(c, pn, ps, pn, ps) # [C, 2, 128, 2, 128]
        arr = arr.transpose(1, 3, 0, 2, 4)  # [2, 2, C, 128, 128]
        return arr.reshape(pn * pn, c, ps, ps) # [4, C, 128, 128]


class _CacheDict(collections.OrderedDict):
    '''
    A fixed-size (LRU-like) dictionary for streaming caches.

    Behaves like a normal dict when `maxsize == 0`; otherwise evicts the
    oldest item when inserting a new item that exceeds `maxsize`.

    Attributes:
        maxsize: Maximum number of items to retain.
    '''

    def __init__(self, maxsize: int, *args, **kwargs):
        '''
        Initialize the cache dictionary.

        Args:
            maxsize:
                Maximum number of items; 0 disables eviction.
            *args:
                Positional arguments forwarded to `OrderedDict`.
            **kwargs:
                Keyword arguments forwarded to `OrderedDict`.
        '''
        super().__init__(*args, **kwargs)
        self.maxsize = maxsize
        assert isinstance(maxsize, int) and maxsize >= 0

    def __setitem__(self, key, value):
        '''
        Insert or update an entry while enforcing `maxsize` eviction.

        Args:
            key:
                Cache key to insert or refresh.
            value:
                Cached value associated with `key`.
        '''
        if self.maxsize == 0:
            super().__setitem__(key, value)
        else:
            # if key exists, move it to the end (newest)
            if key in self:
                del self[key]
            super().__setitem__(key, value)
            # if too many items, remove the oldest
            if len(self) > self.maxsize:
                self.popitem(last=False)  # pop oldest item


# ----- private helpers
def _maybe_flip(
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    '''Apply synchronized random horizontal and vertical flips.'''
    if torch.rand(()) < 0.5:
        x = torchvision.transforms.functional.hflip(x)
        y = torchvision.transforms.functional.hflip(y)
    if torch.rand(()) < 0.5:
        x = torchvision.transforms.functional.vflip(x)
        y = torchvision.transforms.functional.vflip(y)
    return x, y
