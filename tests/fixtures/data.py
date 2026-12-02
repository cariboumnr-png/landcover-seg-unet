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

'''Lazy `DataSpecs` and synthetic `.npz` block fixture builders.'''

from __future__ import annotations

# standard imports
import pathlib
import typing

if typing.TYPE_CHECKING:
    import landseg.core as core


# ----- public builders
def make_in_memory_dataspecs(
    height_width: int = 32,
    root: pathlib.Path | None = None,
) -> core.DataSpecs:
    '''
    Build pure in-memory `DataSpecs` without physical disk blocks.

    Args:
        height_width:
            Spatial tile height and width in pixels.
        root:
            Virtual root directory for split path entries.

    Returns:
        core.DataSpecs:
            In-memory `DataSpecs` contract object.
    '''
    # pylint: disable=import-outside-toplevel
    import landseg.core as core_mod

    base_dir = root or pathlib.Path('/virtual/data')
    return _build_dataspecs(
        core_mod=core_mod,
        height_width=height_width,
        split_paths={
            'train': base_dir / 'train_block.npz',
            'val': base_dir / 'val_block.npz',
            'test': base_dir / 'test_block.npz',
        },
    )


def make_disk_dataspecs(
    block_dir: pathlib.Path,
    height_width: int = 32,
) -> core.DataSpecs:
    '''
    Build `DataSpecs` backed by deterministic `.npz` data blocks.

    Args:
        block_dir:
            Directory where temporary block archives will be written.
        height_width:
            Spatial tile height and width in pixels.

    Returns:
        core.DataSpecs:
            Disk-backed `DataSpecs` contract object.
    '''
    # pylint: disable=import-outside-toplevel
    import numpy
    import landseg.core as core_mod
    import landseg.geopipe.ingest.blocks.assembler as assembler

    rng = numpy.random.default_rng(0)
    raster_data = assembler.RasterReadOutput(
        image_array=rng.random(
            (4, height_width, height_width),
            dtype=numpy.float32,
        ),
        image_nodata=numpy.nan,
        image_band_map={'red': 0, 'green': 1, 'blue': 2, 'dem': 3},
        image_padded_dem=None,
        label_array=rng.integers(
            1,
            3,
            size=(2, height_width, height_width),
            dtype=numpy.int64,
        ),
        label_nodata=255,
        label_specs=_default_label_specs(),
    )
    split_paths: dict[str, pathlib.Path] = {}
    for split, name in (
        ('train', 'train_block'),
        ('val', 'val_block'),
        ('test', 'test_block'),
    ):
        block = assembler.build_data_block(
            name,
            raster_data,
            ignore_index=255,
        )
        fpath = block_dir / f'{name}.npz'
        block.save(fpath)
        split_paths[split] = fpath

    return _build_dataspecs(
        core_mod=core_mod,
        height_width=height_width,
        split_paths=split_paths,
    )


# ----- private helpers
def _default_label_specs() -> dict[str, typing.Any]:
    '''Return canonical two-head categorical label specifications.'''
    return {
        'head_1': {
            'num_cls': 2,
            'ignore_cls': (255,),
            'index_base': 1,
            'class_name': {'1': 'bg', '2': 'fg'},
        },
        'head_2': {
            'num_cls': 3,
            'ignore_cls': (255,),
            'index_base': 1,
            'class_name': {'1': 'c0', '2': 'c1', '3': 'c2'},
        },
    }


def _build_dataspecs(
    *,
    core_mod: typing.Any,
    height_width: int,
    split_paths: dict[str, pathlib.Path],
) -> core.DataSpecs:
    '''Assemble canonical multi-head `DataSpecs` from split paths.'''
    return core_mod.DataSpecs(
        name='test_dataset',
        mode='default',
        meta=core_mod.Meta(
            blk_bytes=1024,
            test_blks_grid=(1, 1),
            label_color_map=None,
            image_specs=core_mod.Meta.Image(
                height_width=height_width,
                array_key='image',
                band_map={'red': 0, 'green': 1, 'blue': 2, 'dem': 3},
            ),
            label_specs=core_mod.Meta.Label(
                ignore_index=255,
                array_key='label',
            ),
        ),
        heads=core_mod.Heads(
            class_counts={
                'head_1': [100, 200],
                'head_2': [50, 150, 250],
            },
            logits_adjust={
                'head_1': [0.2, 0.1],
                'head_2': [0.1, 0.1, 0.1],
            },
            head_parent={'head_1': None, 'head_2': None},
            head_parent_cls={'head_1': None, 'head_2': None},
        ),
        splits=core_mod.Splits(
            train={'train_block': split_paths['train']},
            val={'val_block': split_paths['val']},
            test={'test_block': split_paths['test']},
        ),
        domains=core_mod.Domains(
            train=core_mod.Domains.Dom(
                ids_domain={'train_block': 1},
                vec_domain={'train_block': [0.1, 0.2]},
            ),
            val=core_mod.Domains.Dom(
                ids_domain={'val_block': 2},
                vec_domain={'val_block': [0.3, 0.4]},
            ),
            test=core_mod.Domains.Dom(
                ids_domain={'test_block': 3},
                vec_domain={'test_block': [0.5, 0.6]},
            ),
            ids_num=3,
            vec_dim=2,
        ),
    )
