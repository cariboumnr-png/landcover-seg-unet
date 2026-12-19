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
Construct runtime data specs from prepared dataset artifacts.

This module bridges persisted dataset artifacts and the training stack
by assembling a `DataSpecs` object consumed by models, trainers, and
evaluation routines.

The preparation schema is the single upstream contract: it records the
ingestion schema path and checksum it was materialized from, so training
only needs the preparation directory.

Public APIs:
    - `build_dataspec`: Assemble runtime `DataSpecs` from artifacts.
    - `build_inference_dataspec`: Build minimal `test_only` `DataSpecs`.
'''

# standard imports
import math
import pathlib
import typing
# third-party imports
import numpy
# local imports
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.geopipe.core as geo_core
import landseg.knowledge as knowledge


# ----- public functions
def build_dataspec(
    preparation_paths: artifacts.PreparationPaths,
    *,
    mode: typing.Literal['default', 'single', 'val_only', 'test_only'],
    ids_domain_name: str | None = None,
    vec_domain_name: str | None = None,
    knowledge_root: pathlib.Path | str | None = None,
) -> core.DataSpecs:
    '''
    Build runtime data specification from prepared dataset artifacts.

    Assembles a `DataSpecs` object from the preparation schema, the
    ingestion schema it forwards as upstream provenance, and optional
    categorical or vectorized domain tilemaps.

    Args:
        preparation_paths:
            Canonical path manager for the prepared dataset.
        mode:
            Execution mode governing dataset partition selection.
        ids_domain_name:
            Optional name of categorical domain tilemap artifact.
        vec_domain_name:
            Optional name of continuous/vector domain artifact.
        knowledge_root:
            Optional ecological knowledge root for similarity matrices.

    Returns:
        core.DataSpecs:
            Configured runtime specifications for dataset consumption.

    Raises:
        artifacts.ArtifactError:
            If the schema identifier is unsupported.
        FileNotFoundError:
            If no ingestion schema can be resolved.
    '''
    prep_root = pathlib.Path(preparation_paths.root)
    prepared_schema_fpath = preparation_paths.schema

    # prepared schema
    Ctrl = artifacts.Controller[geo_core.PreparedSchema]
    prepared_schema = Ctrl(
        prepared_schema_fpath,
        schema_id=geo_core.prepared_schema.SCHEMA_ID,
    ).fetch()

    # single-upstream ingestion resolution
    ing_paths = _resolve_ingestion_schema(prepared_schema, prep_root)

    # load ingestion schema
    Ctrl = artifacts.Controller[geo_core.DataSchema]
    data_schema = Ctrl(
        ing_paths.data_blocks.schema,
        schema_id=geo_core.data_schema.SCHEMA_ID
    ).fetch()

    # domain maps live beside the canonical block pool
    ids_domain = (
        _load_domain(ing_paths.domains.domain_map_fpath(ids_domain_name))
        if ids_domain_name
        else None
    )
    vec_domain = (
        _load_domain(ing_paths.domains.domain_map_fpath(vec_domain_name))
        if vec_domain_name
        else None
    )

    # ecological knowledge is optional
    k_paths = (
        artifacts.KnowledgePaths(pathlib.Path(knowledge_root))
        if knowledge_root is not None
        else None
    )

    # return specs
    return core.DataSpecs(
        name=data_schema['dataset']['name'],
        mode=mode,
        meta=_get_meta(data_schema, prepared_schema),
        heads=_get_heads(data_schema, prepared_schema, knowledge_paths=k_paths),
        splits=_get_split(prepared_schema, prep_root),
        domains=_get_domain(prepared_schema, ids_domain, vec_domain)
    )


def build_inference_dataspec(  # pylint: disable=too-many-arguments
    prepared_schema: typing.Mapping[str, typing.Any],
    *,
    patch_size: int,
    height_width: int | None = None,
    domain_ids_num: int = 0,
    domain_vec_dim: int = 0,
    name: str = 'inference',
) -> core.DataSpecs:
    '''
    Build minimal `test_only` `DataSpecs` from a `prepared_schema`.

    Constructs the input band mapping, head class counts, and parent
    hierarchy required to instantiate `MultiHeadUNet` without loading
    upstream ingestion schemas or dataset blocks.

    Args:
        prepared_schema:
            Prepared dataset schema mapping containing `label_stats`
            and `image_band_mapping`.
        patch_size:
            Default spatial patch size in pixels.
        height_width:
            Optional spatial override for model build validation.
        domain_ids_num:
            Discrete domain cardinality override.
        domain_vec_dim:
            Continuous domain vector width override.
        name:
            Logical dataset name label recorded on the `DataSpecs`.

    Returns:
        core.DataSpecs:
            Minimal `mode='test_only'` dataset specifications.
    '''
    counts, head_parent, head_parent_cls = _extract_head_topology(
        prepared_schema
    )
    band_map = {
        str(k): int(v) for k, v in prepared_schema['image_band_mapping'].items()
    }
    no_dom: core.Domains.Dom = {'ids_domain': None, 'vec_domain': None}
    return core.DataSpecs(
        name=name,
        mode='test_only',
        meta=core.Meta(
            blk_bytes=0,
            test_blks_grid=(0, 0),
            label_color_map=None,
            image_specs=core.Meta.Image(
                height_width=int(height_width or patch_size),
                array_key=str(prepared_schema.get('image_array_key', 'image')),
                band_map=band_map,
            ),
            label_specs=core.Meta.Label(
                ignore_index=255,
                array_key=str(prepared_schema.get('label_array_key', 'label')),
            ),
        ),
        heads=core.Heads(
            class_counts=counts,
            logits_adjust={h: [0.0] * len(v) for h, v in counts.items()},
            head_parent=head_parent,
            head_parent_cls=head_parent_cls,
        ),
        splits=core.Splits(train={}, val={}, test={}),
        domains=core.Domains(
            train=dict(no_dom),  # type: ignore[arg-type]
            val=dict(no_dom),    # type: ignore[arg-type]
            test=dict(no_dom),   # type: ignore[arg-type]
            ids_num=int(domain_ids_num),
            vec_dim=int(domain_vec_dim),
        ),
    )


# ----- private helpers
def _resolve_ingestion_schema(
    prepared_schema: geo_core.PreparedSchema,
    prep_root: pathlib.Path | None = None,
) -> artifacts.IngestionPaths:
    '''Resolve the ingestion schema path from forwarded provenance.'''
    artifacts_map = prepared_schema.get('artifacts', {})
    ingestion_schema_fpath = artifacts_map.get('ingestion_schema')
    if ingestion_schema_fpath is None:
        raise FileNotFoundError(
            'Preparation schema has no ingestion provenance '
            f'({prepared_schema.get("schema_id")}). '
            'Re-run data-prepare to upgrade the prepared dataset.'
        )
    try:
        # canon: .../ingested_data/data_blocks/schema.json
        ingestion_root = pathlib.Path(ingestion_schema_fpath).parent.parent
        if not ingestion_root.exists() and prep_root is not None:
            candidate = prep_root.parent / ingestion_root.name
            if candidate.is_dir():
                ingestion_root = candidate
        ingestion_paths = artifacts.IngestionPaths(ingestion_root).validate()
    except Exception as e:
        raise ValueError('Error resolving ingestion pipeline paths') from e

    return ingestion_paths


def _load_domain(fp: pathlib.Path) -> geo_core.DomainTileMap:
    '''Load a DomainTileMap from the specified JSON path.'''
    Ctrl = artifacts.Controller[geo_core.DomainPayload]
    payload = Ctrl(fp, schema_id=geo_core.DomainTileMap.SCHEMA_ID).fetch()
    return geo_core.DomainTileMap.from_payload(payload)


def _get_meta(
    data_schema: geo_core.DataSchema,
    prepared_schema: geo_core.PreparedSchema,
) -> core.Meta:
    '''Populate core.Meta dataclass from schema dictionaries.'''
    dtypes = data_schema['io_conventions']['dtypes']
    img_b = numpy.dtype(dtypes['image']).itemsize
    lbl_b = numpy.dtype(dtypes['label']).itemsize
    img_px = math.prod(data_schema['tensor_shapes']['image']['shape'])
    lbl_px = math.prod(data_schema['tensor_shapes']['label']['shape'])

    test_grid = __calc_test_grid(
        prepared_schema.get('test_blocks'),
        data_schema['tensor_shapes']['image']['W'],
        data_schema['tensor_shapes']['image']['H'],
    )

    return core.Meta(
        test_blks_grid=test_grid,
        blk_bytes=img_b * img_px + lbl_b * lbl_px,
        label_color_map=data_schema['labels']['label_class_color_map'],
        image_specs=core.Meta.Image(
            height_width=data_schema['tensor_shapes']['image']['H'],
            array_key=prepared_schema['image_array_key'],
            band_map=prepared_schema['image_band_mapping'],
        ),
        label_specs=core.Meta.Label(
            array_key=prepared_schema['label_array_key'],
            ignore_index=data_schema['io_conventions']['ignore_index'],
        ),
    )


def __calc_test_grid(
    test_blocks: dict[str, str] | None,
    img_w: int,
    img_h: int,
) -> tuple[int, int]:
    '''Calculate continuous patch grid dimensions for test blocks.'''
    if not test_blocks:
        return 0, 0
    coords = [geo_core.name_xy(b) for b in test_blocks.keys()]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    col = int(round((xmax - xmin) / img_w)) + 1
    row = int(round((ymax - ymin) / img_h)) + 1

    if col * row != len(test_blocks):
        return 0, 0

    expected_positions = {
        (xmin + c * img_w, ymin + r * img_h)
        for c in range(col)
        for r in range(row)
    }
    if set(coords) != expected_positions:
        return 0, 0

    return col, row


def _extract_head_topology(
    prepared_schema: typing.Mapping[str, typing.Any],
) -> tuple[
    dict[str, list[int]],
    dict[str, str | None],
    dict[str, int | None],
]:
    '''Extract ordered class counts and parent hierarchy from schema.'''
    raw_counts = prepared_schema['label_stats']
    heads_schema = prepared_schema.get('heads', {})
    head_order = heads_schema.get('head_names')
    if head_order:
        counts = {
            str(k): [int(c) for c in raw_counts[k]]
            for k in head_order
            if k in raw_counts
        }
        for k, v in raw_counts.items():
            if str(k) not in counts and k != 'original':
                counts[str(k)] = [int(c) for c in v]
    else:
        counts = {
            str(k): [int(c) for c in v]
            for k, v in raw_counts.items()
            if k != 'original'
        }

    parent_map = heads_schema.get('head_parent', {})
    parent_cls_map = heads_schema.get('head_parent_cls', {})
    head_parent = {
        k: (str(parent_map[k]) if parent_map.get(k) is not None else None)
        for k in counts
    }
    head_parent_cls = {
        k: (
            int(parent_cls_map[k])
            if parent_cls_map.get(k) is not None
            else None
        )
        for k in counts
    }
    return counts, head_parent, head_parent_cls


def _get_heads(
    data_schema: geo_core.DataSchema,
    prepared_schema: geo_core.PreparedSchema,
    knowledge_paths: artifacts.KnowledgePaths | None = None
) -> core.Heads:
    '''Populate core.Heads dataclass from schema dictionary.'''
    counts, head_parent, head_parent_cls = _extract_head_topology(
        prepared_schema
    )
    taxonomy, sim_matrices = knowledge.resolve_head_knowledge(
        counts,
        data_schema['labels'].get('label_taxonomy', {}),
        data_schema['labels'].get('label_class_names', {}),
        knowledge_paths.root if knowledge_paths is not None else None,
    )

    return core.Heads(
        class_counts=counts,
        logits_adjust={k: __la_from_count(v) for k, v in counts.items()},
        head_parent=head_parent,
        head_parent_cls=head_parent_cls,
        taxonomy=taxonomy,
        similarity_matrices=sim_matrices,
    )


def __la_from_count(
    ct: list[int],
    t: float = 1.0,
    e: float = 1e-6,
) -> list[float]:
    '''Long-tailed logit adjustment (Menon et al. 2021).'''
    if sum(ct) == 0:
        return [0] * len(ct)
    frequencies = [c / sum(ct) for c in ct]
    return [-t * math.log10(max(x, e)) for x in frequencies]


def _get_split(
    schema: geo_core.PreparedSchema,
    prep_root: pathlib.Path,
) -> core.Splits:
    '''Populate core.Splits dataclass, resolving blocks relocatably.'''
    return core.Splits(
        train=_split_blocks(schema['train_blocks'], prep_root, 'train_blocks'),
        val=_split_blocks(schema['val_blocks'], prep_root, 'val_blocks'),
        test=_split_blocks(schema['test_blocks'], prep_root, 'test_blocks'),
    )


def _split_blocks(
    blocks: dict[str, str],
    prep_root: pathlib.Path,
    subdir: str,
) -> dict[str, pathlib.Path]:
    '''
    Resolve recorded block paths, preferring the preparation root.

    Newer schemas record blocks relative to the preparation root; older
    schemas recorded absolute paths. An absolute path is honoured while
    it exists, then falls back to `<prep_root>/<subdir>/<name>` so a
    relocated or copied prepared directory keeps working.
    '''
    resolved: dict[str, pathlib.Path] = {}
    for name, raw in blocks.items():
        path = pathlib.Path(raw)
        if not path.is_absolute():
            path = prep_root / path
        elif not path.is_file():
            fallback = prep_root / subdir / path.name
            if fallback.is_file():
                path = fallback
        resolved[name] = path
    return resolved


def _get_domain(
    prepared_schema: geo_core.PreparedSchema,
    ids_domain: geo_core.DomainTileMap | None,
    vec_domain: geo_core.DomainTileMap | None
) -> core.Domains:
    '''Populate core.Domains dataclass from schema dictionary.'''
    # get file paths
    train_blocks = prepared_schema['train_blocks']
    val_blocks = prepared_schema['val_blocks']
    test_blocks = prepared_schema['test_blocks']

    # format domains
    train_domain = __parse_domain(train_blocks, ids_domain, vec_domain)
    val_domain = __parse_domain(val_blocks, ids_domain, vec_domain)
    test_domain = __parse_domain(test_blocks, ids_domain, vec_domain)

    return core.Domains(
        train=train_domain,
        val=val_domain,
        test=test_domain,
        ids_num=ids_domain.max_id if ids_domain else -1,
        vec_dim=vec_domain.n_pca_ax if vec_domain else 0
    )


def __parse_domain(
    input_blocks: dict[str, str],
    ids_domain: geo_core.DomainTileMap | None,
    vec_domain: geo_core.DomainTileMap | None
) -> core.Domains.Dom:
    '''Parse blocks into discrete and vector domain mappings.'''
    # early exit
    if not input_blocks:
        return {'ids_domain': None, 'vec_domain': None}

    # prep
    output_ids_domain: dict[str, int] = {}
    output_vec_domain: dict[str, list[float]] = {}

    # index domain if provided
    if ids_domain:
        for coord, dom in ids_domain.items():
            blkname = geo_core.xy_name(coord)
            if blkname in input_blocks:
                if dom['majority'] is None or dom['majority'] < 0:
                    output_ids_domain[blkname] = 0 # default value
                else:
                    output_ids_domain[blkname] = dom['majority']

    # vector domain if provided
    if vec_domain:
        for coord, dom in vec_domain.items():
            blkname = geo_core.xy_name(coord)
            if blkname in input_blocks:
                if dom['pca_feature'] is None:
                    output_vec_domain[blkname] = [0.0] * vec_domain.n_pca_ax
                else:
                    output_vec_domain[blkname] = dom['pca_feature']

    # return
    return {'ids_domain': output_ids_domain, 'vec_domain': output_vec_domain}
