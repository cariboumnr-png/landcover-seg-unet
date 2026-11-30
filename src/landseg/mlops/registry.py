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
Unity Catalog and MLflow Registry publication from baseline catalog.

Resolves a cataloged baseline entry, verifies its representative run
and checkpoint lineage, logs `LandsegPyfuncModel` with bundled
`model_meta.json` and MLflow signature under the representative MLflow
training run, and registers a tagged `ModelVersion`.

Public APIs:
    - `register_unity_catalog_model`: Publish catalog entry to MLflow.
'''

# standard imports
import contextlib
import json
import pathlib
import tempfile
import typing
# third-party imports
import mlflow
import mlflow.pyfunc
# local imports
import landseg
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.geopipe as geopipe
import landseg.mlops.pyfunc as pyfunc
import landseg.mlops.storage as storage
import landseg.runtime as runtime
import landseg.session as session
import landseg.study as study


# ----- public functions
def register_unity_catalog_model(
    # pylint: disable=too-many-arguments,too-many-locals
    exp_root: str | pathlib.Path | None = None,
    catalog: str = 'main',
    schema: str = 'landcover',
    model_name: str = 'landseg_unet',
    *,
    entry_id: str,
    catalog_dpath: str | pathlib.Path | None = None,
    dataspecs: core.DataSpecs | None = None,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
    require_improvement: bool = False,
    dbutils: typing.Any = None,
) -> typing.Any:
    '''
    Publish a cataloged baseline entry as a tagged MLflow ModelVersion.

    Resolves the entry from `study.BaselineCatalog`, inspects its
    representative training run (`RunRecord`, `CheckpointCatalog.final`,
    and `tracker_run_id`), resumes the training run in MLflow, logs a
    self-contained `LandsegPyfuncModel`, and registers a `ModelVersion`
    with cryptographic provenance and data-lineage tags.

    When running outside Databricks without an explicit `tracking_uri`,
    no registration is performed and `'SKIPPED_LOCAL'` is returned.

    Args:
        exp_root:
            Experiment root directory used when `catalog_dpath` is
            omitted. Falls back to runtime defaults when `None`.
        catalog:
            Unity Catalog catalog name (default `'main'`).
        schema:
            Unity Catalog schema name (default `'landcover'`).
        model_name:
            Target registered model name (default `'landseg_unet'`).
        entry_id:
            Immutable catalog entry identifier to publish.
        catalog_dpath:
            Optional explicit catalog directory overriding
            `<exp_root>/artifacts/catalog`.
        dataspecs:
            Optional prebuilt `DataSpecs` overriding on-disk schema
            lookup during `model_meta` construction.
        tags:
            Optional additional string tags attached to the run and
            registered `ModelVersion`.
        tracking_uri:
            Optional explicit MLflow tracking/registry URI for local
            SQLite or remote server publication outside Databricks.
        require_improvement:
            When `True` and `entry.supersedes` is set, skip publication
            (returning `'SKIPPED_NO_IMPROVEMENT'`) unless held-out
            `test` `selection_metric` mean improved over the superseded
            entry (`AC-9`).
        dbutils:
            Optional Databricks `dbutils` instance for path widgets.

    Returns:
        typing.Any:
            Registered `ModelVersion`, `'SKIPPED_LOCAL'`, or
            `'SKIPPED_NO_IMPROVEMENT'`.

    Raises:
        ValueError:
            If the representative run lacks `tracker_run_id`, or if an
            unrelated MLflow run is currently active.
        FileNotFoundError:
            If the representative checkpoint or required preparation
            schema is missing on disk.
    '''
    is_db = runtime.is_databricks()
    if not is_db and not tracking_uri:
        return 'SKIPPED_LOCAL'

    catalog_paths = _resolve_catalog_paths(
        exp_root=exp_root,
        catalog_dpath=catalog_dpath,
        dbutils=dbutils,
    )
    cat_mgr = study.BaselineCatalog(catalog_paths)
    entry = cat_mgr.get(entry_id)
    run_paths, run_record, ckpt_fpath = _resolve_representative_artifacts(
        catalog_paths=catalog_paths,
        entry=entry,
    )

    if require_improvement and not _did_improve_over_superseded(
        cat_mgr=cat_mgr,
        entry=entry,
        run_record=run_record,
    ):
        return 'SKIPPED_NO_IMPROVEMENT'

    tracker_run_id = run_record.tracker_run_id
    if not tracker_run_id:
        raise ValueError(
            f'Representative run {run_paths.run_id!r} for catalog entry '
            f'{entry_id!r} has no recorded tracker_run_id; train with '
            "trackers=['mlflow'] before publishing."
        )

    model_meta = _build_entry_model_meta(
        run_record=run_record,
        dataspecs=dataspecs,
    )
    signature, input_example = pyfunc.build_model_signature_and_example(
        model_meta,
    )
    governance_tags = _build_governance_tags(
        entry=entry,
        run_record=run_record,
        user_tags=tags,
    )

    _configure_mlflow_uris(is_databricks=is_db, tracking_uri=tracking_uri)
    model_uri = _log_pyfunc_to_training_run(
        tracker_run_id=tracker_run_id,
        ckpt_fpath=ckpt_fpath,
        model_meta=model_meta,
        signature=signature,
        input_example=input_example,
        governance_tags=governance_tags,
    )
    return mlflow.register_model(
        model_uri=model_uri,
        name=f'{catalog}.{schema}.{model_name}',
        tags=governance_tags,
    )


# ----- private helpers
def _resolve_catalog_paths(
    *,
    exp_root: str | pathlib.Path | None,
    catalog_dpath: str | pathlib.Path | None,
    dbutils: typing.Any,
) -> artifacts.CatalogPaths:
    '''Resolve catalog storage paths from explicit path or exp_root.'''
    if catalog_dpath is not None:
        return artifacts.CatalogPaths(pathlib.Path(catalog_dpath))
    resolved_root = storage.resolve_exp_root(exp_root, dbutils=dbutils)
    return artifacts.ArtifactPaths.from_exp_root(resolved_root).catalog


def _resolve_representative_artifacts(
    *,
    catalog_paths: artifacts.CatalogPaths,
    entry: study.BaselineCatalogEntry,
) -> tuple[artifacts.SessionPaths, session.RunRecord, pathlib.Path]:
    '''Resolve representative run handle, RunRecord, and final ckpt.'''
    rep_run = entry.representative_run
    run_folder = (catalog_paths.root / str(rep_run['run_folder'])).resolve()
    run_paths = artifacts.SessionPaths.from_run_folder(run_folder)
    run_record = session.RunRecord.from_run(run_paths)

    ckpt_catalog = session.CheckpointCatalog.from_run(run_paths)
    ckpt_fpath = ckpt_catalog.final or run_record.final_checkpoint
    if ckpt_fpath is None or not ckpt_fpath.is_file():
        raise FileNotFoundError(
            f'Final checkpoint missing for representative run '
            f'{run_paths.run_id!r} ({ckpt_fpath})'
        )
    return run_paths, run_record, ckpt_fpath


def _build_entry_model_meta(
    *,
    run_record: session.RunRecord,
    dataspecs: core.DataSpecs | None,
) -> dict[str, typing.Any]:
    '''Build `pyfunc_model_meta` from RunRecord config and dataset specs.'''
    cfg = run_record.identity['config']
    if dataspecs is not None:
        return pyfunc.build_model_meta(config=cfg, dataspecs=dataspecs)

    data_cfg = cfg.get('data', {})
    exec_cfg = cfg.get('execution', {})
    prep_dpath = data_cfg.get('preparation', {}).get('output_dpath')
    if prep_dpath:
        prep_paths = artifacts.PreparationPaths(pathlib.Path(prep_dpath))
    elif exec_cfg.get('exp_root'):
        prep_paths = artifacts.ArtifactPaths.from_exp_root(
            exec_cfg['exp_root']
        ).data_preparation
    else:
        raise FileNotFoundError(
            'RunRecord config lacks data.preparation.output_dpath; '
            'pass dataspecs explicitly to publish.'
        )

    if not prep_paths.schema.is_file():
        raise FileNotFoundError(
            f'Prepared dataset schema missing at {prep_paths.schema}; '
            'pass dataspecs explicitly to publish.'
        )

    prepared_schema = artifacts.Controller[dict[str, typing.Any]](
        prep_paths.schema,
    ).fetch()
    assert prepared_schema is not None

    resolved_specs = _try_build_dataspec(
        cfg=cfg,
        prep_paths=prep_paths,
        prepared_schema=prepared_schema,
    )
    if resolved_specs is not None:
        return pyfunc.build_model_meta(config=cfg, dataspecs=resolved_specs)

    return pyfunc.build_model_meta(
        config=cfg,
        prepared_schema=prepared_schema,
    )


def _try_build_dataspec(
    *,
    cfg: typing.Mapping[str, typing.Any],
    prep_paths: artifacts.PreparationPaths,
    prepared_schema: typing.Mapping[str, typing.Any],
) -> core.DataSpecs | None:
    '''Build full DataSpecs when upstream ingestion schema is accessible.'''
    data_cfg = cfg.get('data', {})
    exec_cfg = cfg.get('execution', {})
    ing_schema = prepared_schema.get('artifacts', {}).get('ingestion_schema')
    if not ing_schema:
        return None
    ing_root = pathlib.Path(str(ing_schema)).parent.parent
    relocated = prep_paths.root.parent / ing_root.name
    if not ing_root.exists() and not relocated.is_dir():
        return None
    spec_cfg = data_cfg.get('specification', {})
    k_root = exec_cfg.get('knowledge_dir')
    if k_root and not pathlib.Path(str(k_root)).exists():
        k_root = None
    return geopipe.build_dataspec(
        prep_paths,
        mode='test_only',
        ids_domain_name=spec_cfg.get('domain_ids_name'),
        vec_domain_name=spec_cfg.get('domain_vec_name'),
        knowledge_root=k_root,
    )


def _build_governance_tags(
    *,
    entry: study.BaselineCatalogEntry,
    run_record: session.RunRecord,
    user_tags: dict[str, str] | None,
) -> dict[str, str]:
    '''Assemble provenance, fingerprint, and environment tags.'''
    framework = run_record.identity.get('framework') or entry.framework
    data_id = run_record.data_identity
    rep_run = entry.representative_run

    provenance: dict[str, str] = {
        'entry_id': str(entry.entry_id),
        'baseline_name': str(entry.baseline_name),
        'comparison_class': str(entry.comparison_class),
        'spec_fingerprint': str(entry.spec_fingerprint),
        'config_fingerprint': str(run_record.config_fingerprint),
        'config_fingerprint_no_seed': str(entry.config_fingerprint_no_seed),
        'representative_run_id': str(rep_run['run_id']),
        'representative_seed': str(rep_run['seed']),
        'run_record_fingerprint': artifacts.compute_fingerprint(
            run_record.payload
        ),
        'catalog_entry_fingerprint': artifacts.compute_fingerprint(
            entry.as_dict
        ),
        'prepared_splits_sha256': str(
            data_id.get('prepared_splits_sha256') or 'none'
        ),
        'prepared_schema_sha256': str(
            data_id.get('prepared_schema_sha256') or 'none'
        ),
        'framework_version': str(
            framework.get('landseg_version') or landseg.__version__
        ),
        'git_commit': str(
            framework.get('git_commit') or runtime.get_git_commit() or 'unknown'
        ),
        'git_dirty': str(
            framework['git_dirty']
            if 'git_dirty' in framework
            else runtime.is_git_dirty()
        ),
        'cluster_id': str(runtime.get_cluster_id()),
        'databricks_runtime': str(runtime.get_runtime_version()),
    }
    if entry.supersedes is not None:
        provenance['supersedes_entry_id'] = str(entry.supersedes)
    if isinstance(entry.source_sweep, dict):
        provenance['source_sweep_study'] = str(
            entry.source_sweep.get('study_name') or ''
        )
        provenance['source_sweep_preset'] = str(
            entry.source_sweep.get('preset_name') or ''
        )
        provenance['source_trial_number'] = str(
            entry.source_sweep.get('trial_number')
        )
        provenance['sweep_summary_fingerprint'] = str(
            entry.source_sweep.get('sweep_summary_fingerprint') or ''
        )
    merged: dict[str, str] = {}
    if user_tags:
        merged.update({str(k): str(v) for k, v in user_tags.items()})
    merged.update(provenance)
    return merged


def _did_improve_over_superseded(
    *,
    cat_mgr: study.BaselineCatalog,
    entry: study.BaselineCatalogEntry,
    run_record: session.RunRecord,
) -> bool:
    '''Return `True` unless `entry.supersedes` exists and was not beaten.'''
    if entry.supersedes is None:
        return True
    ref_entry = cat_mgr.get(entry.supersedes)
    cfg = run_record.identity.get('config')
    mode = (
        cfg.get('session', {})
        .get('orchestration', {})
        .get('monitor', {})
        .get('track_mode')
        if isinstance(cfg, dict)
        else 'max'
    )
    track_mode = str(mode) if mode in ('min', 'max') else 'max'
    comparison = study.compare_entries(
        entry,
        ref_entry,
        track_mode=track_mode,
    )
    metrics_map = comparison['metrics']
    target_metric = (
        entry.selection_metric
        if entry.selection_metric in metrics_map
        else next(iter(metrics_map))
    )
    return bool(metrics_map[target_metric]['improved'])


def _configure_mlflow_uris(
    *,
    is_databricks: bool,
    tracking_uri: str | None,
) -> None:
    '''Configure MLflow tracking and model registry URIs.'''
    effective_tracking = (
        tracking_uri or ('databricks' if is_databricks else None)
    )
    effective_registry = 'databricks-uc' if is_databricks else tracking_uri
    if effective_tracking:
        mlflow.set_tracking_uri(effective_tracking)
    if effective_registry:
        mlflow.set_registry_uri(effective_registry)


def _log_pyfunc_to_training_run(  # pylint: disable=too-many-arguments
    *,
    tracker_run_id: str,
    ckpt_fpath: pathlib.Path,
    model_meta: dict[str, typing.Any],
    signature: typing.Any,
    input_example: dict[str, typing.Any],
    governance_tags: dict[str, str],
) -> str:
    '''Resume training run in MLflow and log bundled Pyfunc model.'''
    run_ctx = _open_training_run_context(tracker_run_id)
    with tempfile.TemporaryDirectory() as tmp_dpath:
        meta_fpath = pathlib.Path(tmp_dpath) / 'model_meta.json'
        meta_fpath.write_text(json.dumps(model_meta), encoding='utf-8')
        with run_ctx:
            mlflow.set_tags(governance_tags)
            model_info = mlflow.pyfunc.log_model(
                name='model',
                python_model=pyfunc.LandsegPyfuncModel(),
                artifacts={
                    'checkpoint': str(ckpt_fpath),
                    'model_meta': str(meta_fpath),
                },
                signature=signature,
                input_example=input_example,
            )
    return str(model_info.model_uri)


def _open_training_run_context(tracker_run_id: str) -> typing.Any:
    '''Return context manager bound to `tracker_run_id` or raise error.'''
    active = mlflow.active_run()
    if active is None:
        return mlflow.start_run(run_id=tracker_run_id)
    if active.info.run_id == tracker_run_id:
        return contextlib.nullcontext(active)

    target_run = mlflow.get_run(tracker_run_id)
    parent_id = target_run.data.tags.get('mlflow.parentRunId')
    if parent_id == active.info.run_id:
        return mlflow.start_run(run_id=tracker_run_id, nested=True)

    raise ValueError(
        f'Another MLflow run ({active.info.run_id}) is currently active; '
        f'cannot resume training run {tracker_run_id}.'
    )
