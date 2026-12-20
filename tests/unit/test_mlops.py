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

'''Boundary contract tests for `landseg.mlops` (ARCHITECTURE.md §4.9).'''

# standard imports
import contextlib
import dataclasses
import json
import pathlib
import types
import typing
# third-party imports
import mlflow
import mlflow.pyfunc
import numpy
import optuna
import pandas
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.mlops as mlops
import landseg.models as models
import landseg.runtime as runtime
import landseg.session as session
import landseg.study as study


# ----- pyfunc model packaging and inference
def test_build_model_meta_from_dataspecs_and_prepared_schema():
    '''
    Given: `RootConfig` paired with `DataSpecs` or a `prepared_schema`.
    When: Calling `mlops.build_model_meta`.
    Then: Emit JSON-serializable metadata excluding `original` stats.
    '''
    cfg = _make_root_config(patch_size=16)
    dataspecs = _make_dummy_dataspecs(height_width=16)
    meta = mlops.build_model_meta(
        config=dataclasses.asdict(cfg),
        dataspecs=dataspecs,
    )

    roundtrip = json.loads(json.dumps(meta))
    assert roundtrip['schema_id'] == mlops.MODEL_META_SCHEMA_ID
    assert roundtrip['patch_size'] == 16
    assert roundtrip['class_counts'] == {
        'landcover': [10, 20, 30, 40],
        'canopy': [50, 50, 25],
    }

    prepared_schema = {
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0, 'green': 1, 'blue': 2},
        'label_stats': {
            'original': [100, 100],
            'landcover': [10, 20, 30, 40],
            'canopy': [50, 50, 25],
        },
        'heads': {
            'head_names': ['landcover', 'canopy'],
            'head_parent': {'landcover': None, 'canopy': 'landcover'},
            'head_parent_cls': {'landcover': None, 'canopy': 1},
        },
    }
    schema_meta = mlops.build_model_meta(
        config=dataclasses.asdict(cfg),
        prepared_schema=prepared_schema,
    )
    assert 'original' not in schema_meta['class_counts']
    assert schema_meta['head_parent']['canopy'] == 'landcover'


def test_build_model_signature_plain_and_conditioned():
    '''
    Given: Plain and FiLM-conditioned `model_meta` dictionaries.
    When: Calling `mlops.build_model_signature_and_example`.
    Then: Expose expected image and domain conditioning input schemas.
    '''
    cfg = _make_root_config(patch_size=16)
    meta = mlops.build_model_meta(
        config=dataclasses.asdict(cfg),
        dataspecs=_make_dummy_dataspecs(height_width=16),
    )
    sig_plain, ex_plain = mlops.build_model_signature_and_example(meta)
    assert [inp.name for inp in sig_plain.inputs] == ['image']
    assert [out.name for out in sig_plain.outputs] == ['landcover', 'canopy']
    assert ex_plain['image'].shape == (1, 3, 16, 16)

    cfg_dom = _make_root_config(patch_size=16, conditioners=['film'])
    cfg_dom.models.conditioner_registry['film'].use_ids = False
    meta_dom = mlops.build_model_meta(
        config=dataclasses.asdict(cfg_dom),
        dataspecs=_make_dummy_dataspecs(
            height_width=16,
            domain_ids_num=4,
            domain_vec_dim=3,
        ),
    )
    sig_dom, ex_dom = mlops.build_model_signature_and_example(meta_dom)
    assert [inp.name for inp in sig_dom.inputs] == ['image', 'vec_domain']
    assert ex_dom['vec_domain'].shape == (1, 3)


def test_pyfunc_save_load_inference_parity(tmp_path):
    '''
    Given: A persisted checkpoint and `model_meta.json` saved via MLflow.
    When: Loading with `mlflow.pyfunc.load_model` and predicting.
    Then: Match direct PyTorch `eval()` outputs on dict and array inputs.
    '''
    torch.manual_seed(7)
    cfg = _make_root_config(patch_size=16)
    dataspecs = _make_dummy_dataspecs(height_width=16)
    pyfunc_dir, ckpt_fp = _save_pyfunc_bundle(
        tmp_path,
        cfg=cfg,
        dataspecs=dataspecs,
    )

    loaded = mlflow.pyfunc.load_model(str(pyfunc_dir))
    patch = numpy.random.default_rng(123).normal(
        size=(2, 3, 16, 16)
    ).astype(numpy.float32)
    pred_dict = loaded.predict({'image': patch})
    pred_arr = loaded.predict(patch)

    rebuilt = _build_test_model(cfg, dataspecs)
    artifacts.load_checkpoint(model=rebuilt, fpath=ckpt_fp, map_device='cpu')
    rebuilt.eval()
    with torch.inference_mode():
        for head, ref in rebuilt(torch.from_numpy(patch)).items():
            ref_arr = ref.cpu().numpy()
            assert numpy.allclose(pred_dict[head], ref_arr, atol=1e-6)
            assert numpy.allclose(pred_arr[head], ref_arr, atol=1e-6)


def test_pyfunc_model_context_and_input_guards(tmp_path):
    '''
    Given: A `LandsegPyfuncModel` wrapper with checkpoint and meta files.
    When: Calling `predict` before load, omitting `model_meta`, passing a
        `DataFrame`, or passing a 3D array.
    Then: Enforce load/artifact/shape guards and support `DataFrame` input.
    '''
    ckpt_fp, meta_fp, _ = _persist_checkpoint_and_meta(
        tmp_path,
        cfg=_make_root_config(patch_size=16),
        dataspecs=_make_dummy_dataspecs(height_width=16),
    )

    wrapper = mlops.LandsegPyfuncModel(device='cpu')
    patch = numpy.zeros((2, 3, 16, 16), dtype=numpy.float32)
    with pytest.raises(RuntimeError, match='not loaded'):
        wrapper.predict(None, patch)
    with pytest.raises(KeyError, match='model_meta'):
        wrapper.load_context(
            typing.cast(
                typing.Any,
                types.SimpleNamespace(artifacts={'checkpoint': str(ckpt_fp)}),
            )
        )
    wrapper.load_context(
        typing.cast(
            typing.Any,
            types.SimpleNamespace(
                artifacts={
                    'checkpoint': str(ckpt_fp),
                    'model_meta': str(meta_fp),
                },
            ),
        )
    )
    df_out = wrapper.predict(
        None,
        pandas.DataFrame({
            'image': [numpy.zeros((3, 16, 16), dtype=numpy.float32)],
        }),
    )
    assert df_out['landcover'].shape == (1, 4, 16, 16)
    with pytest.raises(ValueError, match='4D image'):
        wrapper.predict(None, numpy.zeros((3, 16, 16), dtype=numpy.float32))


def test_pyfunc_v020_stats_v010_compat_and_bundle_loader(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: `pyfunc_model_meta/v0.2.0` with stats and legacy `v0.1.0` meta.
    When: Building meta, loading context, and calling bundle loader.
    Then: Bundle stats, stay compatible with `v0.1.0`, and unwrap models.
    '''
    cfg = _make_root_config(patch_size=16)
    dataspecs = _make_dummy_dataspecs(height_width=16)
    prep_schema = {
        'image_stats': {'band_0': {'current_mean': 1.0, 'std': 2.0}},
        'heads': {'class_names': {'landcover': {'1': 'forest'}}},
    }
    meta_v2 = mlops.build_model_meta(
        config=dataclasses.asdict(cfg),
        dataspecs=dataspecs,
        prepared_schema=prep_schema,
    )
    assert meta_v2['schema_id'] == 'pyfunc_model_meta/v0.2.0'
    assert meta_v2['image_stats'] == prep_schema['image_stats']
    assert meta_v2['class_names'] == prep_schema['heads']['class_names']

    ckpt_fp, meta_fp, _ = _persist_checkpoint_and_meta(
        tmp_path,
        cfg=cfg,
        dataspecs=dataspecs,
    )
    legacy = json.loads(meta_fp.read_text(encoding='utf-8'))
    legacy['schema_id'] = 'pyfunc_model_meta/v0.1.0'
    legacy_fp = tmp_path / 'legacy_meta.json'
    legacy_fp.write_text(json.dumps(legacy), encoding='utf-8')
    wrapper = mlops.LandsegPyfuncModel(device='cpu')
    wrapper.load_context(
        typing.cast(
            typing.Any,
            types.SimpleNamespace(
                artifacts={
                    'checkpoint': str(ckpt_fp),
                    'model_meta': str(legacy_fp),
                },
            ),
        )
    )
    assert wrapper.model is not None

    fake_loaded = types.SimpleNamespace(unwrap_python_model=lambda: wrapper)
    monkeypatch.setattr(mlflow.pyfunc, 'load_model', lambda _uri: fake_loaded)
    model, loaded_meta = mlops.load_pyfunc_inference_bundle(
        'models:/demo/1',
        device='cpu',
    )
    assert model is wrapper.model
    assert loaded_meta['schema_id'] == 'pyfunc_model_meta/v0.1.0'

    bad_loaded = types.SimpleNamespace(unwrap_python_model=object)
    monkeypatch.setattr(mlflow.pyfunc, 'load_model', lambda _uri: bad_loaded)
    with pytest.raises(TypeError, match='LandsegPyfuncModel'):
        mlops.load_pyfunc_inference_bundle('models:/bad/1')


# ----- storage resolution and sweep sync
def test_resolve_exp_root_and_optuna_storage(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: Explicit args, env vars, Databricks flags, and fake `dbutils`.
    When: Calling `resolve_exp_root` and `resolve_optuna_storage`.
    Then: Apply precedence rules and create missing directories if asked.
    '''
    assert mlops.resolve_exp_root('/custom/exp') == pathlib.Path('/custom/exp')
    monkeypatch.setenv('LANDSEG_EXP_ROOT', '/env/exp')
    assert mlops.resolve_exp_root() == pathlib.Path('/env/exp')
    monkeypatch.delenv('LANDSEG_EXP_ROOT', raising=False)
    monkeypatch.delenv('EXP_ROOT', raising=False)
    assert mlops.resolve_exp_root() == pathlib.Path('./experiment')

    widget_store = {
        'exp_root': '/Volumes/cat/sch/vol/exp',
        'optuna_storage': 'sqlite:////local_disk0/study.db',
    }
    fake_db = types.SimpleNamespace(
        widgets=types.SimpleNamespace(get=widget_store.__getitem__)
    )
    exp_p = mlops.resolve_exp_root(dbutils=fake_db)
    assert exp_p == pathlib.Path('/Volumes/cat/sch/vol/exp')
    opt_uri = mlops.resolve_optuna_storage(dbutils=fake_db)
    assert opt_uri == 'sqlite:////local_disk0/study.db'

    target = tmp_path / 'new_exp' / 'nested'
    assert mlops.resolve_exp_root(target, create_if_missing=True) == target
    assert target.is_dir()

    monkeypatch.setenv('DATABRICKS_RUNTIME_VERSION', '15.4')
    assert mlops.resolve_optuna_storage() == 'sqlite:////tmp/optuna.db'
    monkeypatch.delenv('DATABRICKS_RUNTIME_VERSION', raising=False)
    monkeypatch.delenv('DB_CLUSTER_ID', raising=False)
    assert mlops.resolve_optuna_storage() == 'sqlite:///optuna.db'


def test_validate_output_root_local_and_databricks(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: Local and Databricks output root path candidates.
    When: Calling `mlops.validate_output_root`.
    Then: Accept writable local or `/Volumes/` paths and block invalid ones.
    '''
    monkeypatch.setenv('DATABRICKS_RUNTIME_VERSION', '15.4')
    with pytest.raises(ValueError, match='/Volumes/'):
        mlops.validate_output_root('/unsupported/cluster/path')
    vol = '/Volumes/main/landcover/test_vol/run_01'
    validated_vol = str(mlops.validate_output_root(vol, probe_write=False))
    assert validated_vol.replace('\\', '/') == vol

    monkeypatch.delenv('DATABRICKS_RUNTIME_VERSION', raising=False)
    monkeypatch.delenv('DB_CLUSTER_ID', raising=False)
    with pytest.raises(ValueError, match='output_root'):
        mlops.validate_output_root('')
    with pytest.raises(ValueError, match='Workspace'):
        mlops.validate_output_root('/Workspace/Users/researcher/exp')
    assert mlops.validate_output_root(tmp_path / 'valid_out').is_dir()


def test_sync_optuna_study_and_load_trials_without_orphan_ckpt(tmp_path):
    '''
    Given: Completed Optuna trials linked to session `CheckpointCatalog`s.
    When: Calling `sync_optuna_study` and `load_study_trials`.
    Then: Persist `SweepPaths` `SweepSummary` and `trials.csv` without
        writing orphan `*_best.pt` copies, and fall back to JSON.
    '''
    study_name = 'test_sweep_ckpt_sync'
    storage_uri = f"sqlite:///{(tmp_path / 'sweep.db').as_posix()}"
    exp_root = tmp_path / 'exp'

    opt_study = optuna.create_study(
        study_name=study_name,
        storage=storage_uri,
        direction='maximize',
    )
    opt_study.set_user_attr('selection_metric', 'iou')
    opt_study.optimize(
        _make_sync_trial_objective(exp_root, [0.55, 0.88]),
        n_trials=2,
    )
    summary = mlops.sync_optuna_study(
        study_name=study_name,
        exp_root=exp_root,
        storage=storage_uri,
    )
    assert 'best_checkpoint' not in summary
    assert not (exp_root / 'artifacts' / 'checkpoints').exists()
    expected_summary = artifacts.ArtifactPaths.from_exp_root(
        exp_root,
    ).sweeps.summary(study_name)
    assert pathlib.Path(summary['summary_file']) == expected_summary

    df = mlops.load_study_trials(exp_root=exp_root, study_name=study_name)
    assert len(df) == 2

    pathlib.Path(summary['trials_csv']).unlink()
    loaded_json = mlops.load_study_trials(
        exp_root=exp_root,
        study_name=study_name,
    )
    assert loaded_json['schema_id'] == 'sweep_summary/v0.1.0'
    assert loaded_json['best_trial']['value'] == pytest.approx(0.88)


# ----- catalog driven registry and publication gating
def test_register_skips_local_and_rejects_missing_tracker_run_id(
    tmp_path,
    monkeypatch,
):
    '''
    Given: Local runtime without URI and an entry missing `tracker_run_id`.
    When: Calling `mlops.register_unity_catalog_model`.
    Then: Return `SKIPPED_LOCAL` locally and fail fast on missing run ID.
    '''
    monkeypatch.setattr(runtime, 'is_databricks', lambda: False)
    local_res = mlops.register_unity_catalog_model(
        exp_root=tmp_path,
        entry_id='unused',
    )
    assert local_res == 'SKIPPED_LOCAL'

    no_tracker = _create_catalog_fixture(
        tmp_path / 'missing_t',
        entry_id='entry_no_tracker',
        tracker_run_id=None,
    )
    with pytest.raises(ValueError, match='tracker_run_id'):
        mlops.register_unity_catalog_model(
            exp_root=no_tracker['exp_root'],
            entry_id='entry_no_tracker',
            tracking_uri=f"sqlite:///{(tmp_path / 'unused.db').as_posix()}",
        )


def test_register_binds_nested_sqlite_run_and_preserves_parent(tmp_path):
    '''
    Given: An active parent MLflow run with a logged nested child run.
    When: Calling `register_unity_catalog_model` against SQLite registry.
    Then: Bind model version to child `run_id`, set tags, keep parent open.
    '''
    db_fpath = tmp_path / 'nested_registry.db'
    tracking_uri = f'sqlite:///{db_fpath.as_posix()}'
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    exp_name = 'nested_pub'
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(
            exp_name,
            artifact_location=(tmp_path / 'mlruns').as_uri(),
        )
    mlflow.set_experiment(exp_name)

    with mlflow.start_run() as parent_run:
        with mlflow.start_run(nested=True) as child_run:
            child_run_id = child_run.info.run_id
            mlflow.log_metric('val_iou', 0.75, step=0)
        setup = _create_catalog_fixture(
            tmp_path / 'sqlite_pub',
            entry_id='entry_sqlite_v1',
            tracker_run_id=child_run_id,
        )
        mv = mlops.register_unity_catalog_model(
            exp_root=setup['exp_root'],
            entry_id='entry_sqlite_v1',
            tracking_uri=tracking_uri,
            tags={'owner': 'unit-test'},
        )
        active = mlflow.active_run()
        assert active is not None
        assert active.info.run_id == parent_run.info.run_id

    client = mlflow.MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )
    fetched = client.get_model_version(mv.name, mv.version)
    assert fetched.run_id == child_run_id
    assert fetched.tags['owner'] == 'unit-test'
    assert fetched.tags['entry_id'] == 'entry_sqlite_v1'


def test_register_databricks_tags_and_improvement_gate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: Anchor entry (`iou=0.71`), regressed candidate (`0.65`), and
        improved candidate (`0.79`) under mocked Databricks MLflow SDK.
    When: Calling `register_unity_catalog_model(..., require_improvement=True)`.
    Then: Skip regressed candidate and publish improved with lineage tags.
    '''
    setup = _create_catalog_fixture(
        tmp_path,
        entry_id='anchor_e0',
        tracker_run_id='run-e0',
    )
    exp_root = setup['exp_root']
    art_paths = artifacts.ArtifactPaths.from_exp_root(exp_root)
    cat_mgr = study.BaselineCatalog(art_paths.catalog)

    _append_candidate_entry(
        cat_mgr=cat_mgr,
        exp_root=exp_root,
        art_paths=art_paths,
        entry_id='cand_regressed',
        baseline_name='tuned_reg',
        spec_fingerprint='fp_reg',
        tracker_run_id='run-reg',
        iou=0.65,
        supersedes='anchor_e0',
        source_sweep={'study_name': 'quick_s1', 'trial_number': 4},
    )
    _append_candidate_entry(
        cat_mgr=cat_mgr,
        exp_root=exp_root,
        art_paths=art_paths,
        entry_id='cand_improved',
        baseline_name='tuned_imp',
        spec_fingerprint='fp_imp',
        tracker_run_id='run-imp',
        iou=0.79,
        supersedes='anchor_e0',
        source_sweep={
            'study_name': 'quick_s1',
            'preset_name': 'quick',
            'trial_number': 7,
            'sweep_summary_fingerprint': 'swp_fp_1',
        },
    )

    calls: dict[str, typing.Any] = {}
    _install_mock_mlflow(monkeypatch, calls)

    gate_res = mlops.register_unity_catalog_model(
        exp_root=exp_root,
        entry_id='cand_regressed',
        require_improvement=True,
    )
    assert gate_res == 'SKIPPED_NO_IMPROVEMENT'
    assert 'register_tags' not in calls

    mv = mlops.register_unity_catalog_model(
        exp_root=exp_root,
        catalog='org_cat',
        schema='geo_sch',
        model_name='unet_prod',
        entry_id='cand_improved',
        require_improvement=True,
    )
    assert mv.name == 'org_cat.geo_sch.unet_prod'
    assert calls['registry_uri'] == 'databricks-uc'
    assert isinstance(calls['python_model'], mlops.LandsegPyfuncModel)
    reg_tags = calls['register_tags']
    assert reg_tags['supersedes_entry_id'] == 'anchor_e0'
    assert reg_tags['source_sweep_study'] == 'quick_s1'
    assert reg_tags['source_trial_number'] == '7'


# ----- private helpers
def _make_sync_trial_objective(
    exp_root: pathlib.Path,
    scores: list[float],
) -> typing.Callable[[optuna.Trial], float]:
    '''Return an Optuna objective recording checkpoint catalogs per trial.'''
    def _objective(trial: optuna.Trial) -> float:
        run = artifacts.SessionPaths.allocate_run(
            exp_root / 'sessions'
        ).init_pipeline_folders()
        best_pt = run.best_checkpoint('cont_epoch')
        last_pt = run.last_checkpoint('cont_epoch')
        score = scores[trial.number]
        best_pt.write_bytes(b'weights')
        last_pt.write_bytes(b'last')
        cat = session.CheckpointCatalog(run=run)
        cat.record_save(
            'cont',
            last_fpath=last_pt,
            epoch=1,
            best_fpath=best_pt,
            metric=score,
        )
        cat.mark_phase_completed('cont')
        cat.persist()
        trial.set_user_attr('run_folder', str(run.effective_run_folder))
        trial.set_user_attr('selection_metric', 'iou')
        return score

    return _objective


def _append_candidate_entry(  # pylint: disable=too-many-arguments
    *,
    cat_mgr: study.BaselineCatalog,
    exp_root: pathlib.Path,
    art_paths: artifacts.ArtifactPaths,
    entry_id: str,
    baseline_name: str,
    spec_fingerprint: str,
    tracker_run_id: str,
    iou: float,
    supersedes: str,
    source_sweep: dict[str, typing.Any],
) -> None:
    '''Create a completed run and append a candidate entry to `cat_mgr`.'''
    run, _, _ = _create_completed_run(
        exp_root=exp_root,
        art_paths=art_paths,
        tracker_run_id=tracker_run_id,
    )
    cat_mgr.append(
        entry_id=entry_id,
        baseline_name=baseline_name,
        spec_fingerprint=spec_fingerprint,
        comparison_class='tuning_experiment',
        representative_policy='best_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(run, {'iou': iou})],
        supersedes=supersedes,
        source_sweep=source_sweep,
    )


def _install_mock_mlflow(
    monkeypatch: pytest.MonkeyPatch,
    calls: dict[str, typing.Any],
) -> None:
    '''Patch Databricks runtime and MLflow SDK boundary APIs.'''
    monkeypatch.setattr(runtime, 'is_databricks', lambda: True)
    monkeypatch.setattr(runtime, 'get_cluster_id', lambda: 'cluster-9')
    monkeypatch.setattr(runtime, 'get_runtime_version', lambda: '15.4.x')
    monkeypatch.setattr(
        mlflow,
        'set_tracking_uri',
        lambda uri: calls.update({'uri': uri}),
    )
    monkeypatch.setattr(
        mlflow,
        'set_registry_uri',
        lambda uri: calls.update({'registry_uri': uri}),
    )
    monkeypatch.setattr(mlflow, 'active_run', lambda: None)
    monkeypatch.setattr(
        mlflow,
        'set_tags',
        lambda d: calls.update({'run_tags': dict(d)}),
    )

    @contextlib.contextmanager
    def _fake_start_run(*, run_id: str):
        calls['resumed_run_id'] = run_id
        yield types.SimpleNamespace(info=types.SimpleNamespace(run_id=run_id))

    def _fake_log_model(**kwargs):
        calls['python_model'] = kwargs['python_model']
        calls['artifacts'] = dict(kwargs['artifacts'])
        return types.SimpleNamespace(model_uri='models:/m-123')

    def _fake_register_model(*, model_uri: str, name: str, tags: dict):
        calls['register_uri'] = model_uri
        calls['register_tags'] = dict(tags)
        return types.SimpleNamespace(name=name, version='1', run_id='r')

    monkeypatch.setattr(mlflow, 'start_run', _fake_start_run)
    monkeypatch.setattr(mlflow.pyfunc, 'log_model', _fake_log_model)
    monkeypatch.setattr(mlflow, 'register_model', _fake_register_model)


def _make_root_config(
    *,
    patch_size: int,
    conditioners: list[str] | None = None,
) -> configs.RootConfig:
    '''Create lightweight UNet `RootConfig` for CPU unit tests.'''
    cfg = configs.RootConfig()
    cfg.models.model_body = 'unet'
    cfg.models.bottleneck = 'conv'
    cfg.models.set_base_channel(4)
    cfg.models.conditioners = list(conditioners or [])
    cfg.session.dataloader.patch_size = patch_size
    return cfg


def _make_dummy_dataspecs(
    *,
    height_width: int,
    domain_ids_num: int = 0,
    domain_vec_dim: int = 0,
) -> core.DataSpecs:
    '''Build minimal synthetic `DataSpecs` with two prediction heads.'''
    class_counts = {
        'landcover': [10, 20, 30, 40],
        'canopy': [50, 50, 25],
    }
    return core.DataSpecs(
        name='dummy_ds',
        mode='default',
        meta=core.Meta(
            blk_bytes=0,
            test_blks_grid=(0, 0),
            label_color_map=None,
            image_specs=core.Meta.Image(
                height_width=height_width,
                array_key='image',
                band_map={'red': 0, 'green': 1, 'blue': 2},
            ),
            label_specs=core.Meta.Label(
                ignore_index=255,
                array_key='label',
            ),
        ),
        heads=core.Heads(
            class_counts=class_counts,
            logits_adjust={k: [0.0] * len(v) for k, v in class_counts.items()},
            head_parent={'landcover': None, 'canopy': 'landcover'},
            head_parent_cls={'landcover': None, 'canopy': 1},
        ),
        splits=core.Splits(train={}, val={}, test={}),
        domains=core.Domains(
            train={'ids_domain': None, 'vec_domain': None},
            val={'ids_domain': None, 'vec_domain': None},
            test={'ids_domain': None, 'vec_domain': None},
            ids_num=domain_ids_num,
            vec_dim=domain_vec_dim,
        ),
    )


def _build_test_model(cfg: configs.RootConfig, dataspecs: core.DataSpecs):
    '''Assemble a CPU `MultiHeadUNet` model from config and dataspecs.'''
    return models.build_multihead_unet(
        patch_size=cfg.session.dataloader.patch_size,
        dataspecs=dataspecs,
        unet_backbone_config=cfg.models.unet_backbone_config,
        conditioning_config=cfg.models.conditioning_config,
        device='cpu',
        enable_clamp=cfg.models.numeric_safety.enable_clamp,
        clamp_range=tuple(cfg.models.numeric_safety.clamp_range),
    )


def _persist_checkpoint_and_meta(
    tmp_path: pathlib.Path,
    *,
    cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
) -> tuple[pathlib.Path, pathlib.Path, dict[str, typing.Any]]:
    '''Persist a dummy checkpoint and matching `model_meta.json` file.'''
    ckpt_fp = _persist_dummy_checkpoint(
        tmp_path / 'model_ckpt.pt',
        cfg=cfg,
        dataspecs=dataspecs,
    )
    model_meta = mlops.build_model_meta(
        config=dataclasses.asdict(cfg),
        dataspecs=dataspecs,
    )
    meta_fp = tmp_path / 'model_meta.json'
    meta_fp.write_text(json.dumps(model_meta), encoding='utf-8')
    return ckpt_fp, meta_fp, model_meta


def _save_pyfunc_bundle(
    tmp_path: pathlib.Path,
    *,
    cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
) -> tuple[pathlib.Path, pathlib.Path]:
    '''Save a PyFunc model directory and return `(pyfunc_dir, ckpt_fp)`.'''
    ckpt_fp, meta_fp, model_meta = _persist_checkpoint_and_meta(
        tmp_path,
        cfg=cfg,
        dataspecs=dataspecs,
    )
    sig, example = mlops.build_model_signature_and_example(model_meta)
    pyfunc_dir = tmp_path / 'mlflow_pyfunc'
    mlflow.pyfunc.save_model(
        path=str(pyfunc_dir),
        python_model=mlops.LandsegPyfuncModel(device='cpu'),
        artifacts={'checkpoint': str(ckpt_fp), 'model_meta': str(meta_fp)},
        signature=sig,
        input_example=example,
    )
    return pyfunc_dir, ckpt_fp


def _persist_dummy_checkpoint(
    ckpt_fpath: pathlib.Path,
    *,
    cfg: configs.RootConfig,
    dataspecs: core.DataSpecs,
) -> pathlib.Path:
    '''Build a model and persist a seeded checkpoint to `ckpt_fpath`.'''
    model = _build_test_model(cfg, dataspecs)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    artifacts.save_checkpoint(
        model=model,
        fpath=ckpt_fpath,
        ckpt_meta={'metric': 0.5, 'epoch': 1, 'step': 2},
        optimizer=opt,
        scheduler=None,
    )
    return ckpt_fpath


def _create_catalog_fixture(
    tmp_path: pathlib.Path,
    *,
    entry_id: str,
    tracker_run_id: str | None,
) -> dict[str, typing.Any]:
    '''Build minimal SessionPaths, checkpoint, RunRecord, and entry.'''
    exp_root = tmp_path / 'exp_pub'
    art_paths = artifacts.ArtifactPaths.from_exp_root(exp_root)
    prep_paths = art_paths.data_preparation
    prep_paths.root.mkdir(parents=True, exist_ok=True)
    artifacts.Controller[dict[str, typing.Any]](prep_paths.schema).persist({
        'schema_id': 'prepared_schema/v0.1.2',
        'creation_time': '2026-11-28T00:00:00Z',
        'artifacts': {},
        'checksums': {},
        'train_blocks': {},
        'val_blocks': {},
        'test_blocks': {},
        'label_stats': {'landcover': [10, 20, 30]},
        'image_stats': {},
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0, 'green': 1, 'blue': 2},
    })
    run_paths, ckpt_fpath, loaded_rec = _create_completed_run(
        exp_root=exp_root,
        art_paths=art_paths,
        tracker_run_id=tracker_run_id,
    )
    entry = study.BaselineCatalog(art_paths.catalog).append(
        entry_id=entry_id,
        baseline_name='unit_baseline',
        spec_fingerprint='spec_fp_01',
        comparison_class='data_baseline',
        representative_policy='best_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(run_paths, {'iou': 0.71})],
        created_at='2026-11-28T00:06:00Z',
    )
    return {
        'exp_root': exp_root,
        'ckpt': ckpt_fpath,
        'run_record': loaded_rec,
        'entry': entry,
    }


def _create_completed_run(
    *,
    exp_root: pathlib.Path,
    art_paths: artifacts.ArtifactPaths,
    tracker_run_id: str | None,
) -> tuple[artifacts.SessionPaths, pathlib.Path, session.RunRecord]:
    '''Allocate run folder and persist checkpoint, catalog, RunRecord.'''
    prep_paths = art_paths.data_preparation
    cfg = _make_root_config(patch_size=16)
    cfg.execution.exp_root = str(exp_root)
    cfg.data.preparation.output_dpath = str(prep_paths.root)
    cfg.session.seed = 42

    model = _build_test_model(cfg, _dummy_dataspecs(16))
    run_paths = artifacts.SessionPaths.allocate_run(art_paths.session.root)
    ckpt_fpath = run_paths.checkpoints / 'phase0_best.pt'
    artifacts.save_checkpoint(
        model=model,
        fpath=ckpt_fpath,
        ckpt_meta={'metric': 0.75, 'epoch': 1, 'step': 2},
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        scheduler=None,
    )
    ckpt_cat = session.CheckpointCatalog(run=run_paths)
    ckpt_cat.record_save(
        'phase0',
        last_fpath=ckpt_fpath,
        epoch=1,
        best_fpath=ckpt_fpath,
        metric=0.75,
    )
    ckpt_cat.mark_phase_completed('phase0')
    ckpt_cat.persist()

    identity = session.RunRecord.build_identity(
        config_dict=cfg.as_dict,
        seed=42,
        deterministic=True,
        environment={'device': 'cpu'},
        preparation_paths=prep_paths,
        framework={
            'landseg_version': '0.8.0',
            'git_commit': 'deadbeef',
            'git_dirty': False,
        },
        started_at='2026-11-28T00:00:00Z',
    )
    rec = session.RunRecord.start(
        run=run_paths,
        identity=identity,
        selection_metric_name='iou',
        tracker_run_id=tracker_run_id,
    )
    rec.finalize(
        status='COMPLETED',
        final_checkpoint=ckpt_fpath,
        selection_metric_name='iou',
        selection_metric_value=0.75,
        tracker_run_id=tracker_run_id,
        completed_at='2026-11-28T00:05:00Z',
    )
    return run_paths, ckpt_fpath, session.RunRecord.from_run(run_paths)


def _dummy_dataspecs(height_width: int) -> core.DataSpecs:
    '''Create matching minimal `DataSpecs` for CPU test checkpoint.'''
    return core.DataSpecs(
        name='unit_reg',
        mode='default',
        meta=core.Meta(
            blk_bytes=0,
            test_blks_grid=(0, 0),
            label_color_map=None,
            image_specs=core.Meta.Image(
                height_width=height_width,
                array_key='image',
                band_map={'red': 0, 'green': 1, 'blue': 2},
            ),
            label_specs=core.Meta.Label(
                ignore_index=255,
                array_key='label',
            ),
        ),
        heads=core.Heads(
            class_counts={'landcover': [10, 20, 30]},
            logits_adjust={'landcover': [0.0, 0.0, 0.0]},
            head_parent={'landcover': None},
            head_parent_cls={'landcover': None},
        ),
        splits=core.Splits(train={}, val={}, test={}),
        domains=core.Domains(
            train={'ids_domain': None, 'vec_domain': None},
            val={'ids_domain': None, 'vec_domain': None},
            test={'ids_domain': None, 'vec_domain': None},
            ids_num=0,
            vec_dim=0,
        ),
    )
