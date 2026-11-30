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

'''Unit tests for catalog-driven `landseg.mlops.registry`.'''

# standard imports
import contextlib
import json
import pathlib
import types
import typing
# third-party imports
import mlflow
import mlflow.pyfunc
import omegaconf
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.mlops as mlops
import landseg.mlops.registry as registry_mod
import landseg.models as models
import landseg.session as session
import landseg.session.instrumentation.dashboards.ml_flow as ml_flow_mod
import landseg.study as study


# ----- unit tests
def test_register_skips_when_local_without_tracking_uri(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: A local runtime outside Databricks with no `tracking_uri`.
    When: Calling `register_unity_catalog_model`.
    Then: Return `'SKIPPED_LOCAL'` without invoking MLflow APIs.
    '''
    monkeypatch.setattr(registry_mod.runtime, 'is_databricks', lambda: False)
    called: list[str] = []
    monkeypatch.setattr(
        registry_mod.mlflow,
        'register_model',
        lambda **kwargs: called.append(str(kwargs)),
    )

    result = mlops.register_unity_catalog_model(
        exp_root=tmp_path,
        entry_id='entry_unused',
    )
    assert result == 'SKIPPED_LOCAL'
    assert not called


def test_registry_removes_legacy_manifest_and_checkpoint_probes():
    '''
    Given: Refactored `landseg.mlops.registry` module.
    When: Inspecting private helpers for removed probing functions.
    Then: Neither `_probe_manifest_hash` nor `_resolve_checkpoint`
        exists in `landseg.mlops.registry`.
    '''
    assert not hasattr(registry_mod, '_probe_manifest_hash')
    assert not hasattr(registry_mod, '_resolve_checkpoint')


def test_register_fails_fast_when_representative_missing_tracker_run_id(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: A catalog entry whose representative `RunRecord` lacks
        `tracker_run_id`.
    When: Calling `register_unity_catalog_model` with a `tracking_uri`.
    Then: Raise a clear `ValueError` naming `tracker_run_id`.
    '''
    monkeypatch.setattr(registry_mod.runtime, 'is_databricks', lambda: False)
    setup = _create_catalog_fixture(
        tmp_path,
        entry_id='entry_no_tracker',
        tracker_run_id=None,
    )

    with pytest.raises(ValueError, match='tracker_run_id'):
        mlops.register_unity_catalog_model(
            exp_root=setup['exp_root'],
            entry_id='entry_no_tracker',
            tracking_uri=f'sqlite:///{(tmp_path / "mlflow.db").as_posix()}',
        )


def test_register_databricks_mock_logs_pyfunc_and_sets_governance_tags(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: A catalog entry with representative `tracker_run_id` inside a
        mocked Databricks runtime.
    When: Calling `register_unity_catalog_model`.
    Then: Configure `'databricks-uc'`, resume the training run, log
        `LandsegPyfuncModel` with checkpoint + metadata, and register
        with provenance tags.
    '''
    setup = _create_catalog_fixture(
        tmp_path,
        entry_id='entry_dbx_v1',
        tracker_run_id='mlflow_train_run_01',
    )
    calls: dict[str, typing.Any] = {}
    _install_mock_mlflow(monkeypatch, calls)

    res = mlops.register_unity_catalog_model(
        exp_root=setup['exp_root'],
        catalog='org_cat',
        schema='geo_sch',
        model_name='unet_prod',
        entry_id='entry_dbx_v1',
        tags={'stage': 'candidate'},
    )

    assert res.name == 'org_cat.geo_sch.unet_prod'
    assert calls['tracking_uri'] == 'databricks'
    assert calls['registry_uri'] == 'databricks-uc'
    assert calls['resumed_run_id'] == 'mlflow_train_run_01'
    assert isinstance(calls['python_model'], mlops.LandsegPyfuncModel)
    assert pathlib.Path(calls['artifacts']['checkpoint']) == setup['ckpt']

    meta_payload = calls['model_meta']
    assert meta_payload['schema_id'] == mlops.MODEL_META_SCHEMA_ID
    assert meta_payload['class_counts'] == {'landcover': [10, 20, 30]}
    assert calls['signature'] is not None
    assert 'image' in calls['input_example']

    reg_tags = calls['register_tags']
    assert reg_tags['entry_id'] == 'entry_dbx_v1'
    assert reg_tags['stage'] == 'candidate'
    assert reg_tags['cluster_id'] == 'cluster-9'
    assert reg_tags['databricks_runtime'] == '15.4.x-gpu-ml-scala2.12'
    assert (
        reg_tags['run_record_fingerprint']
        == artifacts.compute_fingerprint(setup['run_record'].payload)
    )
    assert (
        reg_tags['catalog_entry_fingerprint']
        == artifacts.compute_fingerprint(setup['entry'].as_dict)
    )
    assert (
        reg_tags['prepared_schema_sha256']
        == setup['run_record'].data_identity['prepared_schema_sha256']
    )


def test_register_local_sqlite_binds_run_id_and_model_version_tags(
    tmp_path: pathlib.Path,
):
    '''
    Given: A finished local SQLite MLflow training run linked in a
        catalog entry.
    When: Calling `register_unity_catalog_model` with that SQLite URI.
    Then: Register a `ModelVersion` pointing to the training `run_id`
        with provenance tags and callable `models:/...` Pyfunc load.
    '''
    db_fpath = tmp_path / 'registry_test.db'
    tracking_uri = f'sqlite:///{db_fpath.as_posix()}'
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    if mlflow.get_experiment_by_name('unit_registry_pub') is None:
        mlflow.create_experiment(
            'unit_registry_pub',
            artifact_location=(tmp_path / 'mlruns').as_uri(),
        )
    mlflow.set_experiment('unit_registry_pub')
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_metric('val_iou', 0.75, step=0)

    setup = _create_catalog_fixture(
        tmp_path,
        entry_id='entry_sqlite_v1',
        tracker_run_id=run_id,
    )
    mv = mlops.register_unity_catalog_model(
        exp_root=setup['exp_root'],
        entry_id='entry_sqlite_v1',
        tracking_uri=tracking_uri,
        tags={'owner': 'unit-test'},
    )

    client = mlflow.MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )
    fetched = client.get_model_version(mv.name, mv.version)
    assert fetched.run_id == run_id
    assert fetched.tags['owner'] == 'unit-test'
    assert fetched.tags['entry_id'] == 'entry_sqlite_v1'
    assert (
        fetched.tags['run_record_fingerprint']
        == artifacts.compute_fingerprint(setup['run_record'].payload)
    )
    assert (
        fetched.tags['catalog_entry_fingerprint']
        == artifacts.compute_fingerprint(setup['entry'].as_dict)
    )


def test_mlflow_nested_runs_and_publication_under_active_parent_run(
    tmp_path: pathlib.Path,
):
    '''
    Given: An active parent MLflow run (simulating Databricks Notebook
        context) across two `MLFlowTracker` sessions.
    When: Logging conflicting per-seed params, closing each tracker, and
        publishing one seed via `register_unity_catalog_model`.
    Then: Isolate each seed in its own nested MLflow run with truthful
        `terminal_status` and resume the representative child run
        cleanly while the parent run stays active.
    '''
    db_fpath = tmp_path / 'nested_registry.db'
    tracking_uri = f'sqlite:///{db_fpath.as_posix()}'
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    exp_name = 'nested_parent_pub'
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(
            exp_name,
            artifact_location=(tmp_path / 'nested_mlruns').as_uri(),
        )
    mlflow.set_experiment(exp_name)

    with mlflow.start_run() as parent_run:
        tracker_a = ml_flow_mod.MLFlowTracker(
            tracking_uri,
            artifact_path=exp_name,
        )
        run_id_a = tracker_a.run_id
        tracker_a.log_params('seed', 42)
        tracker_a.close('COMPLETED')

        tracker_b = ml_flow_mod.MLFlowTracker(
            tracking_uri,
            artifact_path=exp_name,
        )
        run_id_b = tracker_b.run_id
        tracker_b.log_params('seed', 43)
        tracker_b.close('COMPLETED')

        assert run_id_a is not None and run_id_b is not None
        assert run_id_a != parent_run.info.run_id
        assert run_id_b != parent_run.info.run_id
        assert run_id_a != run_id_b
        assert mlflow.get_run(run_id_b).data.tags['terminal_status'] == (
            'COMPLETED'
        )

        setup = _create_catalog_fixture(
            tmp_path,
            entry_id='entry_nested_v1',
            tracker_run_id=run_id_b,
        )
        mv = mlops.register_unity_catalog_model(
            exp_root=setup['exp_root'],
            entry_id='entry_nested_v1',
            tracking_uri=tracking_uri,
        )
        active_now = mlflow.active_run()
        assert active_now is not None
        assert active_now.info.run_id == parent_run.info.run_id

    client = mlflow.MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )
    fetched = client.get_model_version(mv.name, mv.version)
    assert fetched.run_id == run_id_b


def test_register_forwards_sweep_lineage_tags_and_gates_regression(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: An anchor catalog entry (`iou=0.71`) and two promoted entries
        (`regressed` with `iou=0.65` vs `improved` with `iou=0.79`)
        carrying `supersedes` and `source_sweep` metadata.
    When: Calling `register_unity_catalog_model` with
        `require_improvement=True`.
    Then: Skip the regressed entry with `'SKIPPED_NO_IMPROVEMENT'` and
        publish the improved entry with `supersedes_entry_id` and
        `source_sweep_*` governance tags (AC-9).
    '''
    setup = _create_catalog_fixture(
        tmp_path,
        entry_id='anchor_e0',
        tracker_run_id='run-e0',
    )
    exp_root = setup['exp_root']
    art_paths = artifacts.ArtifactPaths.from_exp_root(exp_root)
    cat_mgr = study.BaselineCatalog(art_paths.catalog)

    reg_run, _, _ = _create_completed_run(
        exp_root=exp_root,
        art_paths=art_paths,
        tracker_run_id='run-regressed',
    )
    cat_mgr.append(
        entry_id='cand_regressed',
        baseline_name='tuned_reg',
        spec_fingerprint='fp_reg',
        comparison_class='tuning_experiment',
        representative_policy='best_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(reg_run, {'iou': 0.65})],
        supersedes='anchor_e0',
        source_sweep={
            'study_name': 'quick_s1',
            'preset_name': 'quick',
            'trial_number': 4,
            'sweep_summary_fingerprint': 'swp_fp_1',
        },
    )

    imp_run, _, _ = _create_completed_run(
        exp_root=exp_root,
        art_paths=art_paths,
        tracker_run_id='run-improved',
    )
    cat_mgr.append(
        entry_id='cand_improved',
        baseline_name='tuned_imp',
        spec_fingerprint='fp_imp',
        comparison_class='tuning_experiment',
        representative_policy='best_seed',
        selection_metric='iou',
        evaluation_metrics=['iou'],
        seed_evaluations=[(imp_run, {'iou': 0.79})],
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

    skipped = mlops.register_unity_catalog_model(
        exp_root=exp_root,
        entry_id='cand_regressed',
        require_improvement=True,
    )
    assert skipped == 'SKIPPED_NO_IMPROVEMENT'
    assert 'register_tags' not in calls

    published = mlops.register_unity_catalog_model(
        exp_root=exp_root,
        entry_id='cand_improved',
        require_improvement=True,
    )
    assert published.version == '1'
    reg_tags = calls['register_tags']
    assert reg_tags['comparison_class'] == 'tuning_experiment'
    assert reg_tags['supersedes_entry_id'] == 'anchor_e0'
    assert reg_tags['source_sweep_study'] == 'quick_s1'
    assert reg_tags['source_sweep_preset'] == 'quick'
    assert reg_tags['source_trial_number'] == '7'
    assert reg_tags['sweep_summary_fingerprint'] == 'swp_fp_1'


# ----- private helpers
def _install_mock_mlflow(
    monkeypatch: pytest.MonkeyPatch,
    calls: dict[str, typing.Any],
) -> None:
    '''Monkeypatch Databricks runtime and MLflow client APIs cleanly.'''
    monkeypatch.setattr(registry_mod.runtime, 'is_databricks', lambda: True)
    monkeypatch.setattr(
        registry_mod.runtime,
        'get_cluster_id',
        lambda: 'cluster-9',
    )
    monkeypatch.setattr(
        registry_mod.runtime,
        'get_runtime_version',
        lambda: '15.4.x-gpu-ml-scala2.12',
    )
    monkeypatch.setattr(
        registry_mod.mlflow,
        'set_tracking_uri',
        lambda uri: calls.update({'tracking_uri': uri}),
    )
    monkeypatch.setattr(
        registry_mod.mlflow,
        'set_registry_uri',
        lambda uri: calls.update({'registry_uri': uri}),
    )
    monkeypatch.setattr(registry_mod.mlflow, 'active_run', lambda: None)
    monkeypatch.setattr(
        registry_mod.mlflow,
        'set_tags',
        lambda tags_dict: calls.update({'run_tags': dict(tags_dict)}),
    )

    @contextlib.contextmanager
    def _fake_start_run(*, run_id: str):
        calls['resumed_run_id'] = run_id
        yield types.SimpleNamespace(info=types.SimpleNamespace(run_id=run_id))

    def _fake_log_model(**kwargs):
        calls['python_model'] = kwargs['python_model']
        calls['artifacts'] = dict(kwargs['artifacts'])
        meta_fp = pathlib.Path(kwargs['artifacts']['model_meta'])
        calls['model_meta'] = json.loads(meta_fp.read_text(encoding='utf-8'))
        calls['signature'] = kwargs['signature']
        calls['input_example'] = kwargs['input_example']
        return types.SimpleNamespace(model_uri='models:/m-123')

    def _fake_register_model(*, model_uri: str, name: str, tags: dict):
        calls['register_uri'] = model_uri
        calls['register_tags'] = dict(tags)
        return types.SimpleNamespace(name=name, version='1', run_id='r')

    monkeypatch.setattr(registry_mod.mlflow, 'start_run', _fake_start_run)
    monkeypatch.setattr(
        registry_mod.mlflow.pyfunc,
        'log_model',
        _fake_log_model,
    )
    monkeypatch.setattr(
        registry_mod.mlflow,
        'register_model',
        _fake_register_model,
    )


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
    cfg = omegaconf.OmegaConf.to_object(
        omegaconf.OmegaConf.structured(configs.RootConfig)
    )
    assert isinstance(cfg, configs.RootConfig)
    cfg.execution.exp_root = str(exp_root)
    cfg.data.preparation.output_dpath = str(prep_paths.root)
    cfg.models.model_body = 'unet'
    cfg.models.bottleneck = 'conv'
    cfg.models.set_base_channel(4)
    cfg.models.conditioners = []
    cfg.session.seed = 42
    cfg.session.dataloader.patch_size = 16

    model = models.build_multihead_unet(
        patch_size=16,
        dataspecs=_dummy_dataspecs(16),
        unet_backbone_config=cfg.models.unet_backbone_config,
        conditioning_config=cfg.models.conditioning_config,
        device='cpu',
    )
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
            'landseg_version': '0.6.0',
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
