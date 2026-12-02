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

'''Boundary unit tests for `landseg.execution`.'''

# standard imports
import json
import pathlib
import types
import typing
# third-party imports
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution as execution
import landseg.geopipe as geopipe
import landseg.models as models
import landseg.runtime as runtime
import landseg.session as session
import landseg.visual as visual
import tests.fixtures.configs as fixture_configs
import tests.fixtures.models as fixture_models


# ----- dispatch & preflight contracts
def test_execute_command_dispatch_and_errors(tmp_path):
    '''
    Given: A RootConfig configured for preflight or unknown commands.
    When: Calling `execution.execute_command`.
    Then: Dispatch preflight and raise KeyError for invalid commands.
    '''
    preflight_cfg = fixture_configs.make_root_config(
        tmp_path,
        command='preflight',
    )
    preflight_cfg.execution.preflight_target = 'model-train'
    res = execution.execute_command(preflight_cfg)
    assert isinstance(res, execution.PreflightResult)
    assert res.target == 'model-train'

    with pytest.raises(KeyError, match='Unknown command'):
        execution.execute_command(configs.RootConfig(command='bad-command'))

    bad_pre = configs.RootConfig(
        command='preflight',
        execution=configs.ExecutionContext(preflight_target='unknown'),
    )
    with pytest.raises(KeyError, match='not supported for preflight'):
        execution.execute_command(bad_pre)


def test_run_preflight_blocked_ready_strict_and_all(
    tmp_path,
    dummy_data_paths,
):
    '''
    Given: RootConfig instances missing vs holding valid world-grid
        inputs.
    When: Calling `execution.run_preflight` across single and `'all'`
        targets.
    Then: Return BLOCKED vs READY, enforce strict mode, and emit report.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='world-grid')
    cfg.data.world_grid.mode = 'ref'
    cfg.data.world_grid.ref_fpath = str(tmp_path / 'missing_ref.tif')

    blocked = execution.run_preflight(cfg, target='world-grid', exp_root=tmp_path)
    assert isinstance(blocked, execution.PreflightResult)
    assert blocked.status == 'BLOCKED'
    assert blocked.is_ready is False
    assert blocked.errors

    cfg.execution.preflight_strict_mode = True
    with pytest.raises(RuntimeError, match='Strict preflight validation failed'):
        execution.run_preflight(cfg, target='world-grid', exp_root=tmp_path)

    cfg.execution.preflight_strict_mode = False
    cfg.data.world_grid.ref_fpath = dummy_data_paths.extent
    ready = execution.run_preflight(cfg, target='world-grid', exp_root=tmp_path)
    assert isinstance(ready, execution.PreflightResult)
    assert ready.status == 'READY'
    assert ready.is_ready is True

    all_res = execution.run_preflight(cfg, target='all', exp_root=tmp_path)
    assert isinstance(all_res, list)
    assert 'world-grid' in {res.target for res in all_res}
    assert any(tmp_path.rglob('*preflight*'))


# ----- geospatial atomic & batch pipeline contracts
def test_world_grid_pipeline_success(tmp_path, dummy_data_paths):
    '''
    Given: Valid extent reference raster and world-grid configuration.
    When: Executing `'world-grid'` via `execution.execute_command`.
    Then: Produce canonical world grid JSON and SUCCESS report on disk.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='world-grid')
    art = artifacts.ArtifactPaths.from_config(cfg)
    cfg.data.world_grid.mode = 'ref'
    cfg.data.world_grid.output_dpath = str(art.world_grid.root)
    cfg.data.world_grid.ref_fpath = dummy_data_paths.extent
    cfg.data.world_grid.tile_size = (256, 256)
    cfg.data.world_grid.tile_stride = (128, 128)

    execution.execute_command(cfg)

    grid_fpath = art.world_grid.root / 'grid_row_256_128_col_256_128.json'
    assert grid_fpath.is_file()
    grid_data = json.loads(grid_fpath.read_text(encoding='utf-8'))
    assert grid_data.get('schema_id') == 'grid_layout_payload/v0.1.0'
    assert len(grid_data['data']) > 0

    report = json.loads(art.world_grid.report.read_text(encoding='utf-8'))
    assert report['status'] == 'SUCCESS'
    assert report['grid']['grid_fpath'] == str(grid_fpath)
    assert report['total_tiles'] == len(grid_data['data'])


def test_data_harmonize_pipeline_contracts(tmp_path, monkeypatch):
    '''
    Given: World-grid prerequisite states and stubbed `geopipe` boundary.
    When: Executing `'data-harmonize'` via `execution.execute_command`.
    Then: Reject missing upstream, delegate success, and propagate
        errors.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='data-harmonize')
    with pytest.raises(RuntimeError, match='Preflight validation failed'):
        execution.execute_command(cfg)

    art = artifacts.ArtifactPaths.from_config(cfg)
    art.world_grid.root.mkdir(parents=True, exist_ok=True)
    grid_fp = art.world_grid.root / 'grid.json'
    artifacts.Controller[dict](grid_fp).persist({'data': []})
    artifacts.Controller[dict](art.world_grid.report).persist({
        'status': 'SUCCESS',
        'grid': {'grid_fpath': str(grid_fp)},
    })
    manifest_fp = tmp_path / 'dataset_manifest.json'
    manifest_fp.write_text('{}', encoding='utf-8')
    cfg.data.harmonization.dataset_manifest = str(manifest_fp)

    monkeypatch.setattr(
        geopipe,
        'validate_grid_reference',
        lambda *_a, **_k: {
            'grid_id': 'g1',
            'tiles': 4,
            'grid_fpath': str(grid_fp),
            'report_fpath': str(art.world_grid.report),
        },
    )
    monkeypatch.setattr(
        geopipe,
        'validate_manifest_contract',
        lambda *_a, **_k: {'entry_count': 1, 'dataset_manifest': str(manifest_fp)},
    )
    calls: list[tuple[typing.Any, typing.Any, pathlib.Path]] = []
    monkeypatch.setattr(
        geopipe,
        'run_data_harmonization_stage',
        lambda h_cfg, p_paths, g_rep: calls.append((h_cfg, p_paths, g_rep)),
    )

    execution.execute_command(cfg)
    assert len(calls) == 1
    assert calls[0][2] == art.world_grid.report
    assert (art.data_harmonization.root / 'run_0001' / 'config.json').is_file()

    def _fail_harm(*_a):
        raise RuntimeError('Harmonization failed unexpectedly')

    monkeypatch.setattr(geopipe, 'run_data_harmonization_stage', _fail_harm)
    with pytest.raises(RuntimeError, match='Harmonization failed unexpectedly'):
        execution.execute_command(cfg)


def test_batch_data_ingest_pipeline_contracts(tmp_path, monkeypatch):
    '''
    Given: Empty vs pending harmonization batch records in `geopipe`.
    When: Executing `'data-ingest'` via `execution.execute_command`.
    Then: Skip no-op batches, run pending records, and propagate errors.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='data-ingest')
    ran: list[typing.Any] = []
    monkeypatch.setattr(
        geopipe,
        'resolve_pending_ingestion_batches',
        lambda *_a, **_kw: [],
    )
    pool_ok = {'schema_exists': False, 'grid_id': 'g1'}
    monkeypatch.setattr(geopipe, 'validate_pool_compatibility', lambda *_a, **_k: pool_ok)
    skip = {'status': 'skip', 'message': 'ok'}
    monkeypatch.setattr(geopipe, 'validate_raster_alignment', lambda *_a, **_k: skip)
    monkeypatch.setattr(geopipe, 'validate_feature_specs', lambda *_a, **_k: skip)
    monkeypatch.setattr(
        geopipe,
        'run_data_ingestion_stage',
        lambda *_a, harmonization_record=None, **_kw: ran.append(harmonization_record),
    )

    execution.execute_command(cfg)
    assert not ran

    art = artifacts.ArtifactPaths.from_config(cfg)
    artifacts.Controller[dict](art.data_harmonization.runs_manifest).persist({
        'u1': {'status': 'SUCCESS', 'run_id': 'run_0001'},
        'u2': {'status': 'SUCCESS', 'run_id': 'run_0002'},
    })
    batches = [
        {'run_uid': 'u1', 'run_id': 'run_0001'},
        {'run_uid': 'u2', 'run_id': 'run_0002'},
    ]
    monkeypatch.setattr(
        geopipe,
        'resolve_pending_ingestion_batches',
        lambda *_a, **_kw: batches,
    )

    execution.execute_command(cfg)
    assert ran == batches

    def _fail_ingest(*_a, **_kw):
        raise RuntimeError('Ingestion failed unexpectedly')

    monkeypatch.setattr(geopipe, 'run_data_ingestion_stage', _fail_ingest)
    with pytest.raises(RuntimeError, match='Ingestion failed unexpectedly'):
        execution.execute_command(cfg)


def test_data_prepare_pipeline_contracts(tmp_path, monkeypatch):
    '''
    Given: Missing vs ready upstream ingestion artifacts.
    When: Executing `'data-prepare'` via `execution.execute_command`.
    Then: Fail missing upstream, delegate preparation, and raise errors.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='data-prepare')
    with pytest.raises(RuntimeError, match='Preflight validation failed'):
        execution.execute_command(cfg)

    art = artifacts.ArtifactPaths.from_config(cfg)
    artifacts.Controller[dict](art.data_ingestion.data_blocks.catalog).persist(
        {'test_block': {}}
    )
    artifacts.Controller[dict](art.data_ingestion.data_blocks.schema).persist({})
    artifacts.Controller[dict](art.data_ingestion.runs_manifest).persist(
        {'u1': {'status': 'SUCCESS', 'run_id': 'run_0001'}}
    )
    prep_ok = {'focal_head': None, 'features': {}, 'target_heads': {}}
    monkeypatch.setattr(
        geopipe,
        'validate_prepare_semantics',
        lambda *_a, **_k: prep_ok,
    )
    calls: list[tuple[typing.Any, typing.Any, typing.Any]] = []
    monkeypatch.setattr(
        geopipe,
        'run_data_preparation_stage',
        lambda p_cfg, up, out: calls.append((p_cfg, up, out)),
    )

    execution.execute_command(cfg)
    assert len(calls) == 1
    assert (art.data_preparation.root / 'config.json').is_file()

    def _fail_prep(*_a):
        raise RuntimeError('partitioning failure')

    monkeypatch.setattr(geopipe, 'run_data_preparation_stage', _fail_prep)
    with pytest.raises(RuntimeError, match='partitioning failure'):
        execution.execute_command(cfg)


# ----- model training & evaluation pipeline contracts
def test_model_train_validation_and_seeding_order(
    tmp_path,
    monkeypatch,
    micro_dataspecs,
    runtime_env_stubber,
    dummy_checkpoint_recorder,
):
    '''
    Given: Configured `model-train` with preparation states and seed rules.
    When: Executing `'model-train'` missing prep, FAILED prep, unseeded, and
        seeded with visuals.
    Then: Reject missing/FAILED prep or unseeded train, seed before build,
        generate curves/previews, and write `COMPLETED` report.
    '''
    cfg = fixture_configs.make_root_config(
        tmp_path,
        command='model-train',
        seed=None,
    )
    with pytest.raises(RuntimeError, match='Preflight validation failed'):
        execution.execute_command(cfg)

    art = artifacts.ArtifactPaths.from_config(cfg)
    prep_rep = artifacts.Controller[dict](art.data_preparation.report)
    prep_rep.persist({'status': 'FAILED'})
    with pytest.raises(RuntimeError, match='status is "FAILED"'):
        execution.execute_command(cfg)

    prep_rep.persist({'status': 'SUCCESS'})
    monkeypatch.setattr(geopipe, 'build_dataspec', lambda *_a, **_k: micro_dataspecs)
    with pytest.raises(ValueError, match='session.seed must be set'):
        execution.execute_command(cfg)

    cfg.session.seed, cfg.session.deterministic = 77, True
    state = _install_train_stubs(
        monkeypatch,
        runtime_env_stubber,
        dummy_checkpoint_recorder,
    )
    execution.execute_command(cfg)

    assert state['call_order'] == ['seed:77:True', 'model', 'model']
    assert state['contexts'][0].seed == 77
    assert state['contexts'][0].deterministic is True
    assert state['contexts'][0].run_record_identity['seed'] == 77
    assert state['curve_calls'] and state['curve_calls'][0][0] == state['steps']
    assert len(state['preview_calls']) == 1

    rep = artifacts.Controller[dict](
        art.session.root / 'run_0002' / 'report.json'
    ).fetch()
    assert rep and rep['status'] == 'COMPLETED'
    assert rep['results']['best_value'] == 0.92


def test_model_train_preview_skip_failure_and_interrupt(
    tmp_path,
    monkeypatch,
    micro_dataspecs,
    runtime_env_stubber,
    dummy_checkpoint_recorder,
):
    '''
    Given: A seeded `model-train` configuration and stubbed runner.
    When: Inference preview returns None, runner raises RuntimeError, or
        runner raises KeyboardInterrupt.
    Then: Skip preview plotting on None and record FAILED / INTERRUPTED.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='model-train', seed=7)
    art = artifacts.ArtifactPaths.from_config(cfg)
    artifacts.Controller[dict](art.data_preparation.report).persist({'status': 'SUCCESS'})
    monkeypatch.setattr(geopipe, 'build_dataspec', lambda *_a, **_k: micro_dataspecs)
    state = _install_train_stubs(
        monkeypatch,
        runtime_env_stubber,
        dummy_checkpoint_recorder,
    )

    state['mode']['infer_none'] = True
    execution.execute_command(cfg)
    assert not state['preview_calls']

    state['mode']['state'] = 'FAILED'
    with pytest.raises(RuntimeError, match='CUDA out of memory'):
        execution.execute_command(cfg)
    rep_fail = artifacts.Controller[dict](
        art.session.root / 'run_0002' / 'report.json'
    ).fetch()
    assert rep_fail and rep_fail['status'] == 'FAILED'

    state['mode']['state'] = 'INTERRUPTED'
    with pytest.raises(KeyboardInterrupt):
        execution.execute_command(cfg)
    rep_int = artifacts.Controller[dict](
        art.session.root / 'run_0003' / 'report.json'
    ).fetch()
    assert rep_int and rep_int['status'] == 'INTERRUPTED'


def test_model_evaluate_contracts_and_checkpoint_loading(
    tmp_path,
    monkeypatch,
    micro_dataspecs,
):
    '''
    Given: A saved PyTorch linear checkpoint and configured
        `model-evaluate`.
    When: Running invalid config/splits, empty split, failure, or success.
    Then: Reject invalid inputs, load weights before eval, and persist
        metrics.
    '''
    chk_file, fresh = _create_eval_checkpoint(tmp_path)
    cfg = fixture_configs.make_root_config(tmp_path, command='model-evaluate')
    cfg.session.evaluation.checkpoint = str(chk_file)
    cfg.session.evaluation.split = 'invalid'
    with pytest.raises(configs.ConfigValidationError):
        cfg.session.evaluation.validate()

    cfg.session.evaluation.checkpoint = str(tmp_path / 'missing.pt')
    cfg.session.evaluation.split = 'val'
    with pytest.raises(RuntimeError, match='Preflight validation failed'):
        execution.execute_command(cfg)

    cfg.session.evaluation.checkpoint = str(chk_file)
    art = artifacts.ArtifactPaths.from_config(cfg)
    artifacts.Controller[dict](art.data_preparation.report).persist({'status': 'SUCCESS'})
    state = _install_eval_stubs(monkeypatch, micro_dataspecs, fresh)

    cfg.session.evaluation.split = 'test'
    with pytest.raises(RuntimeError, match='has no blocks in prepared dataset'):
        execution.execute_command(cfg)

    state['empty_split'] = False
    execution.execute_command(cfg)
    assert len(state['observed']) == 1
    assert torch.allclose(state['observed'][0], torch.full_like(fresh.weight, 3.25))
    assert torch.allclose(fresh.bias, torch.full_like(fresh.bias, 1.5))

    eval_out = artifacts.Controller[dict](
        art.session.root / 'run_0002' / 'evaluation.json'
    ).fetch()
    assert eval_out is not None
    assert eval_out['target_metrics']['iou'] == pytest.approx(0.72)
    assert eval_out['target_metrics']['gem'] == pytest.approx(17.0 / 20.0)

    state['fail'] = True
    with pytest.raises(RuntimeError, match='evaluation error'):
        execution.execute_command(cfg)
    rep_fail = artifacts.Controller[dict](
        art.session.root / 'run_0003' / 'report.json'
    ).fetch()
    assert rep_fail and rep_fail['status'] == 'FAILED'


# ----- private helpers
def _install_train_stubs(
    monkeypatch: pytest.MonkeyPatch,
    runtime_env_stubber: typing.Any,
    dummy_checkpoint_recorder: typing.Any,
) -> dict[str, typing.Any]:
    '''Install boundary stubs for `model-train` tests and return state.'''
    steps = [{'global_epoch': 1, 'epoch_in_phase': 1}]
    state: dict[str, typing.Any] = {
        'call_order': [],
        'contexts': [],
        'curve_calls': [],
        'preview_calls': [],
        'steps': steps,
        'mode': {'state': 'COMPLETED', 'infer_none': False},
    }
    monkeypatch.setattr(
        runtime,
        'seed_everything',
        lambda seed, *, deterministic=False: state['call_order'].append(
            f'seed:{seed}:{deterministic}'
        ),
    )
    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: (
            state['call_order'].append('model')
            or fixture_models.make_fake_multihead_model()
        ),
    )
    runtime_env_stubber()
    monkeypatch.setattr(
        visual,
        'generate_training_curves',
        lambda rows, out_fp: state['curve_calls'].append((rows, out_fp)) or out_fp,
    )
    monkeypatch.setattr(
        visual,
        'generate_prediction_previews',
        lambda res, ds, fps: state['preview_calls'].append((res, ds, fps)) or fps,
    )

    def _build_runner(*, context, **_kw):
        state['contexts'].append(context)
        sp = context.session_paths

        def _execute():
            if state['mode']['state'] == 'FAILED':
                raise RuntimeError('CUDA out of memory')
            if state['mode']['state'] == 'INTERRUPTED':
                raise KeyboardInterrupt()
            artifacts.Controller[dict](sp.step_results).persist({
                'schema_id': 'step_results/v0.1.0',
                'status': 'COMPLETED',
                'steps': steps,
            })
            dummy_checkpoint_recorder(sp, 0.92)
            return 0.92

        return types.SimpleNamespace(execute=_execute)

    monkeypatch.setattr(session, 'build_session_runner', _build_runner)
    monkeypatch.setattr(
        session,
        'run_preview_inference',
        lambda **_kw: (
            None if state['mode']['infer_none']
            else types.SimpleNamespace(infer_preds={'head_1': object()})
        ),
    )
    return state


def _create_eval_checkpoint(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, torch.nn.Linear]:
    '''Persist a deterministic linear model checkpoint for eval tests.'''
    saved = torch.nn.Linear(4, 2)
    with torch.no_grad():
        saved.weight.fill_(3.25)
        saved.bias.fill_(1.5)
    chk_file = tmp_path / 'trained_best.pt'
    artifacts.save_checkpoint(
        model=typing.cast(typing.Any, saved),
        fpath=chk_file,
        ckpt_meta={'metric': 0.72, 'epoch': 1, 'step': 2},
        optimizer=torch.optim.SGD(saved.parameters(), lr=0.1),
        scheduler=None,
    )
    fresh = torch.nn.Linear(4, 2)
    with torch.no_grad():
        fresh.weight.zero_()
        fresh.bias.zero_()
    return chk_file, fresh


def _install_eval_stubs(
    monkeypatch: pytest.MonkeyPatch,
    micro_dataspecs: core.DataSpecs,
    fresh: torch.nn.Linear,
) -> dict[str, typing.Any]:
    '''Install boundary stubs for `model-evaluate` verification.'''
    saved_test = dict(micro_dataspecs.splits.test)
    state: dict[str, typing.Any] = {
        'fail': False,
        'empty_split': True,
        'observed': [],
    }

    def _build_ds(*_a, **_kw):
        if state['empty_split']:
            micro_dataspecs.splits.test.clear()
        elif not micro_dataspecs.splits.test:
            micro_dataspecs.splits.test.update(saved_test)
        return micro_dataspecs

    def _run_epoch(_ep: int) -> core.SessionStepResults:
        if state['fail']:
            raise RuntimeError('evaluation error')
        state['observed'].append(fresh.weight.detach().clone())
        return core.SessionStepResults(
            validation=core.ValStepResults(
                head_metrics={
                    'landcover': core.AccumulatedMetrics(
                        cmatrix=[[8, 2], [1, 9]],
                        mean=0.72,
                    )
                },
                mtl_metrics={},
            )
        )

    monkeypatch.setattr(geopipe, 'build_dataspec', _build_ds)
    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: fixture_models.make_fake_multihead_model(),
    )
    monkeypatch.setattr(
        session,
        'build_session_runner',
        lambda **_kw: types.SimpleNamespace(
            evaluator=types.SimpleNamespace(model=fresh, device='cpu'),
            set_head_state=lambda **_kw: None,
            run_epoch=_run_epoch,
        ),
    )
    return state
