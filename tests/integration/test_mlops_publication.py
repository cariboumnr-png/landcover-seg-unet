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
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution as execution
import landseg.geopipe as geopipe
import landseg.mlops as mlops
import landseg.models as models
import landseg.session as session
import landseg.study as study


# ----- catalog publication integration tests
def test_catalog_publication_fresh_subprocess_parity_and_lineage(
    tmp_path: pathlib.Path,
    prepared_dummy_dataset,
    cpu_baseline_config_factory,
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
    prep_root = prepared_dummy_dataset(tmp_path)
    exp_root = tmp_path / 'exp_pub'
    uri = f'sqlite:///{(tmp_path / "mlflow_store.db").as_posix()}'

    try:
        cfg = cpu_baseline_config_factory(
            exp_root=exp_root,
            prep_root=prep_root,
            baseline_name='pub_unet_v1',
            seeds=[42],
            mlflow_uri=uri,
        )
        entry_id = execution.execute_command(cfg)['entry_id']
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
        _assert_subprocess_inference_parity(
            tmp_path=tmp_path,
            rep_rec=rep_rec,
            ckpt_fpath=session.CheckpointCatalog.from_run(rep_run).final,
            tracking_uri=uri,
            model_uri=f'models:/{mv.name}/{mv.version}',
        )
    finally:
        torch.use_deterministic_algorithms(False)


def _assert_subprocess_inference_parity(
    *,
    tmp_path: pathlib.Path,
    rep_rec: session.RunRecord,
    ckpt_fpath: pathlib.Path,
    tracking_uri: str,
    model_uri: str,
) -> None:
    '''Assert pyfunc subprocess predictions match direct checkpoint eval.'''
    prep_root = tmp_path / 'prepared_data'
    patch, expected = _run_direct_checkpoint_inference(
        rep_rec=rep_rec,
        prep_root=prep_root,
        ckpt_fpath=ckpt_fpath,
    )
    preds = _predict_without_prepared_data(
        tmp_path=tmp_path,
        prep_root=prep_root,
        tracking_uri=tracking_uri,
        model_uri=model_uri,
        patch=patch,
    )
    assert set(preds.keys()) == set(expected.keys())
    for head, ref in expected.items():
        assert numpy.allclose(preds[head], ref, atol=1e-6)


# ----- private helpers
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
    return typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(merged),
    ).models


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
