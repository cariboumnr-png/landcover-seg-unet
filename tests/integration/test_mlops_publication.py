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

'''End-to-end catalog publication and serving tests (ADR-0071 AC-9).'''

# standard imports
import pathlib
import subprocess
import sys
import typing
# third-party imports
import mlflow
import numpy
import omegaconf
import torch
# local imports
import landseg.adapters.api as api
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.pipelines as pipelines
import landseg.execution.workflows.batch_ingest as batch_ingest
import landseg.execution.workflows.study_baseline as study_baseline
import landseg.geopipe as geopipe
import landseg.mlops as mlops
import landseg.models as models
import landseg.session as session
import landseg.study as study


# ----- catalog publication integration tests
def test_catalog_publication_fresh_subprocess_parity_and_lineage(
    tmp_path: pathlib.Path,
    dummy_data_paths: typing.Any,
):
    '''
    Given: A 1-epoch seeded baseline executed with MLflow tracking.
    When: Publishing entry via `register_unity_catalog_model` and
        loading `ModelVersion` in a fresh subprocess with
        `prepared_data` is hidden.
    Then: Subprocess pyfunc inference matches direct checkpoint
        inference within floating-point tolerance, and `ModelVersion`
        links to `tracker_run_id` and catalog entry fingerprints.
    '''
    prep_root = _prepare_dummy_dataset(tmp_path, dummy_data_paths)
    exp_root = tmp_path / 'exp_pub'
    uri = f'sqlite:///{(tmp_path / "mlflow_store.db").as_posix()}'

    try:
        entry_id = _run_single_seed_mlflow_baseline(
            exp_root=exp_root,
            prep_root=prep_root,
            tracking_uri=uri,
        )['entry_id']
        mv = mlops.register_unity_catalog_model(
            exp_root=exp_root,
            entry_id=entry_id,
            tracking_uri=uri,
            tags={'release_channel': 'ac9'},
        )
        rep_run, rep_rec, catalog_entry = _load_representative_provenance(
            exp_root=exp_root,
            entry_id=entry_id,
        )
        _assert_registry_lineage_and_tags(
            tracking_uri=uri,
            mv=mv,
            rep_rec=rep_rec,
            catalog_entry=catalog_entry,
        )

        # Build direct reference prediction before hiding prepared_data.
        patch, expected = _run_direct_checkpoint_inference(
            rep_rec=rep_rec,
            prep_root=prep_root,
            ckpt_fpath=session.CheckpointCatalog.from_run(rep_run).final,
        )

        # Hide prepared_data to prove fresh subprocess needs no dataset.
        preds = _predict_without_prepared_data(
            tmp_path=tmp_path,
            prep_root=prep_root,
            tracking_uri=uri,
            model_uri=f'models:/{mv.name}/{mv.version}',
            patch=patch,
        )

        assert set(preds.keys()) == set(expected.keys())
        for head, ref in expected.items():
            assert numpy.allclose(preds[head], ref, atol=1e-6)
    finally:
        torch.use_deterministic_algorithms(False)


# ----- private helpers
def _prepare_dummy_dataset(
    tmp_path: pathlib.Path,
    dummy_data_paths: typing.Any,
) -> pathlib.Path:
    '''Run ETL pipeline stages once to produce prepared dummy data.'''
    schema = api.WorldGridConfigurator(experiment_root=tmp_path / 'etl').cfg
    schema.execution.verbosity = 'silent'

    grid_cfg = schema.data.world_grid
    grid_cfg.mode = 'ref'
    grid_cfg.output_dpath = str(tmp_path / 'world_grids')
    grid_cfg.ref_fpath = dummy_data_paths.extent
    grid_cfg.tile_size = (256, 256)
    grid_cfg.tile_stride = (128, 128)

    harm_cfg = schema.data.harmonization
    harm_cfg.dataset_manifest = dummy_data_paths.manifest
    harm_cfg.output_dpath = str(tmp_path / 'harmonized')

    ingest_cfg = schema.data.ingestion
    ingest_cfg.output_dpath = str(tmp_path / 'ingested_data')
    ingest_cfg.rebuild = True

    prep_root = tmp_path / 'prepared_data'
    prep_cfg = schema.data.preparation
    prep_cfg.output_dpath = str(prep_root)
    prep_cfg.rebuild = True
    prep_cfg.datasetview.valid_pxs = {'image': 0.05}
    prep_cfg.datasetview.focal_target = None
    prep_cfg.partition.val_ratio = 0.2
    prep_cfg.partition.test_ratio = 0.1
    prep_cfg.partition.buffer_step = 1
    prep_cfg.scoring.reward = {0: 1.0}
    prep_cfg.scoring.alpha = 1.0
    prep_cfg.scoring.beta = 0.5
    prep_cfg.hydration.max_skew_rate = 1.5

    pipelines.WorldGridGeneration(schema).run()
    pipelines.DataHarmonization(schema).run()
    batch_ingest.execute_batch_ingest(schema)
    pipelines.DataPreparation(schema).run()
    return prep_root


def _run_single_seed_mlflow_baseline(
    *,
    exp_root: pathlib.Path,
    prep_root: pathlib.Path,
    tracking_uri: str,
) -> dict[str, typing.Any]:
    '''Execute 1-seed 1-epoch baseline logging to SQLite MLflow.'''
    builder = api.StudyBaselineConfigurator(
        experiment_root=exp_root,
        upstream_dpath=prep_root,
        deterministic=True,
    )
    builder.set_baseline(
        'pub_unet_v1',
        seeds=[42],
        comparison_class='data_baseline',
        allow_dirty=True,
    )
    builder.set_model(body='unet', bottleneck='conv', base_channel=4)
    builder.set_data_loading(batch_size=2, patch_size=16)
    builder.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    builder.set_device('cpu')
    builder.set_trackers(['mlflow'], tracking_uri=tracking_uri)

    cfg = builder.running_root_config
    cfg.execution.verbosity = 'silent'
    cfg.session.engine.engine_exec.use_amp = False
    return study_baseline.execute_study_baseline(cfg)


def _load_representative_provenance(
    *,
    exp_root: pathlib.Path,
    entry_id: str,
) -> tuple[
    artifacts.SessionPaths,
    session.RunRecord,
    study.BaselineCatalogEntry,
]:
    '''Resolve catalog entry and representative RunRecord on disk.'''
    cat_paths = artifacts.ArtifactPaths.from_exp_root(exp_root).catalog
    cat_entry = study.BaselineCatalog(cat_paths).get(entry_id)
    rep_folder = (
        cat_paths.root / str(cat_entry.representative_run['run_folder'])
    ).resolve()
    rep_run = artifacts.SessionPaths.from_run_folder(rep_folder)
    rep_rec = session.RunRecord.from_run(rep_run)
    return rep_run, rep_rec, cat_entry


def _assert_registry_lineage_and_tags(
    *,
    tracking_uri: str,
    mv: typing.Any,
    rep_rec: session.RunRecord,
    catalog_entry: study.BaselineCatalogEntry,
) -> None:
    '''Verify registered ModelVersion run lineage and fingerprints.'''
    client = mlflow.MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )
    fetched = client.get_model_version(mv.name, mv.version)
    assert rep_rec.tracker_run_id is not None
    assert fetched.run_id == rep_rec.tracker_run_id
    assert fetched.tags['release_channel'] == 'ac9'
    assert (
        fetched.tags['run_record_fingerprint']
        == artifacts.compute_fingerprint(rep_rec.payload)
    )
    assert (
        fetched.tags['catalog_entry_fingerprint']
        == artifacts.compute_fingerprint(catalog_entry.as_dict)
    )
    assert (
        fetched.tags['prepared_splits_sha256']
        == rep_rec.data_identity['prepared_splits_sha256']
    )
    assert (
        fetched.tags['prepared_schema_sha256']
        == rep_rec.data_identity['prepared_schema_sha256']
    )


def _run_direct_checkpoint_inference(
    *,
    rep_rec: session.RunRecord,
    prep_root: pathlib.Path,
    ckpt_fpath: pathlib.Path,
) -> tuple[numpy.ndarray, dict[str, numpy.ndarray]]:
    '''Run direct `MultiHeadUNet` + `load_checkpoint` inference.'''
    dataspecs = geopipe.build_dataspec(
        artifacts.PreparationPaths(prep_root),
        mode='test_only',
    )
    model_meta = mlops.build_model_meta(
        config=rep_rec.identity['config'],
        dataspecs=dataspecs,
    )
    models_cfg = _reconstruct_models_config(model_meta['models'])
    ref_device = 'cuda' if torch.cuda.is_available() else 'cpu'

    direct_model = models.build_multihead_unet(
        patch_size=int(model_meta['patch_size']),
        dataspecs=dataspecs,
        unet_backbone_config=models_cfg.unet_backbone_config,
        conditioning_config=models_cfg.conditioning_config,
        device=ref_device,
        enable_clamp=models_cfg.numeric_safety.enable_clamp,
        clamp_range=tuple(models_cfg.numeric_safety.clamp_range),
    )
    direct_model.to(ref_device)
    artifacts.load_checkpoint(
        model=direct_model,
        fpath=ckpt_fpath,
        map_device=ref_device,
    )
    direct_model.eval()

    rng = numpy.random.default_rng(99)
    p_sz = int(model_meta['patch_size'])
    patch = rng.normal(
        size=(1, dataspecs.meta.image_specs.num_channels, p_sz, p_sz),
    ).astype(numpy.float32)

    with torch.inference_mode():
        out = direct_model(torch.from_numpy(patch).to(ref_device))
    return patch, {h: t.cpu().numpy() for h, t in out.items()}


def _predict_without_prepared_data(
    *,
    tmp_path: pathlib.Path,
    prep_root: pathlib.Path,
    tracking_uri: str,
    model_uri: str,
    patch: numpy.ndarray,
) -> dict[str, numpy.ndarray]:
    '''Temporarily hide prepared_data and infer inside fresh subprocess.'''
    hidden_prep = tmp_path / 'prepared_data_hidden'
    prep_root.rename(hidden_prep)
    try:
        return _predict_in_fresh_subprocess(
            tmp_path=tmp_path,
            tracking_uri=tracking_uri,
            model_uri=model_uri,
            patch=patch,
        )
    finally:
        hidden_prep.rename(prep_root)


def _reconstruct_models_config(raw_models: dict[str, typing.Any]) -> typing.Any:
    '''Reconstruct structured `ModelsConfig` from serialized dict.'''
    base = omegaconf.OmegaConf.structured(configs.RootConfig)
    merged = omegaconf.OmegaConf.merge(
        base,
        omegaconf.OmegaConf.create({'models': raw_models}),
    )
    return omegaconf.OmegaConf.to_object(merged).models


def _predict_in_fresh_subprocess(
    *,
    tmp_path: pathlib.Path,
    tracking_uri: str,
    model_uri: str,
    patch: numpy.ndarray,
) -> dict[str, numpy.ndarray]:
    '''Spawn isolated subprocess to load registered Pyfunc and predict.'''
    sub_dir = tmp_path / 'isolated_cwd'
    sub_dir.mkdir(parents=True, exist_ok=True)
    in_fpath = sub_dir / 'patch.npy'
    out_fpath = sub_dir / 'preds.npz'
    numpy.save(in_fpath, patch)

    child_code = '\n'.join([
        'import sys, mlflow, mlflow.pyfunc, numpy',
        'tracking_uri, model_uri, in_fp, out_fp = sys.argv[1:5]',
        'mlflow.set_tracking_uri(tracking_uri)',
        'mlflow.set_registry_uri(tracking_uri)',
        'model = mlflow.pyfunc.load_model(model_uri)',
        'patch = numpy.load(in_fp)',
        'preds = model.predict({"image": patch})',
        'numpy.savez(out_fp, **preds)',
    ])
    subprocess.run(
        [
            sys.executable,
            '-c',
            child_code,
            tracking_uri,
            model_uri,
            str(in_fpath),
            str(out_fpath),
        ],
        cwd=str(sub_dir),
        check=True,
    )
    with numpy.load(out_fpath) as loaded_npz:
        return {k: loaded_npz[k] for k in loaded_npz.files}
