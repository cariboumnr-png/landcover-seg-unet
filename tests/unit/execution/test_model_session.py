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

'''Boundary unit tests for `landseg.execution` model and overfit flows.'''

# standard imports
import dataclasses
import json
import pathlib
import types
import typing
# third-party imports
import numpy
import pytest
import rasterio
import rasterio.crs
import rasterio.transform
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution as execution
import landseg.geopipe as geopipe
import landseg.mlops as mlops
import landseg.models as models
import landseg.runtime as runtime
import landseg.session as session
import landseg.visual as visual
import tests.fixtures.configs as fixture_configs
import tests.fixtures.models as fixture_models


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


# ----- diagnostic workflow contracts
def test_diagnose_overfit_workflow_contracts(
    tmp_path,
    monkeypatch,
    micro_dataspecs,
):
    '''
    Given: A `RootConfig` targeting `diagnose-overfit` and scripted
        runner outcomes.
    When: Reaching target IoU, exhausting max epochs, or hitting dataspec
        error.
    Then: Persist `SUCCESS` or `FAILED` summary and propagate error.
    '''
    cfg = fixture_configs.make_root_config(
        tmp_path,
        command='diagnose-overfit',
    )
    monkeypatch.setattr(
        geopipe,
        'build_overfit_dataspec',
        lambda **_k: micro_dataspecs,
    )
    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: fixture_models.make_fake_multihead_model(),
    )
    monkeypatch.setattr(runtime, 'resolve_device', lambda _dev: 'cpu')
    monkeypatch.setattr('landseg._constants.OVERFIT_MAX_EPOCH', 3)

    @dataclasses.dataclass
    class _EpochRes:
        loss: float
        target_metrics: float
        training: types.SimpleNamespace = dataclasses.field(init=False)
        validation: types.SimpleNamespace = dataclasses.field(
            default_factory=types.SimpleNamespace,
        )

        def __post_init__(self):
            self.training = types.SimpleNamespace(total_objective=self.loss)

        def track(self, _metric_name: str, _heads: object) -> None:
            '''No-op metric tracker for stub.'''

    script = [_EpochRes(0.4, 0.72), _EpochRes(0.01, 0.995)]
    calls: dict[str, typing.Any] = {'epochs': 0, 'active_heads': None}

    def _run_ep(ep: int) -> _EpochRes:
        calls['epochs'] += 1
        return script[min(ep - 1, len(script) - 1)]

    monkeypatch.setattr(
        session,
        'build_session_runner',
        lambda **_k: types.SimpleNamespace(
            set_head_state=lambda *, active_heads: calls.update(
                {'active_heads': active_heads},
            ),
            run_epoch=_run_ep,
        ),
    )

    execution.execute_command(cfg)
    assert calls['epochs'] == 2
    summary_fp = (
        tmp_path / 'results' / 'overfit_test' / 'log' / 'overfit_summary.json'
    )
    summary = json.loads(summary_fp.read_text(encoding='utf-8'))
    assert summary['status'] == 'SUCCESS'
    assert summary['results']['overfit_reached'] is True

    calls['epochs'] = 0
    script[:] = [_EpochRes(0.3, 0.55)]
    execution.execute_command(cfg)
    miss = json.loads(summary_fp.read_text(encoding='utf-8'))
    assert miss['status'] == 'FAILED'
    assert miss['results']['final_epoch'] == 3

    def _boom(**_kw):
        raise ValueError('No valid block for testing is found')

    monkeypatch.setattr(geopipe, 'build_overfit_dataspec', _boom)
    with pytest.raises(ValueError, match='No valid block'):
        execution.execute_command(cfg)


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


def test_model_predict_preflight_checks_and_dispatch(
    tmp_path,
    monkeypatch,
    dummy_geotiff_factory,
):
    '''
    Given: A `model-predict` config with missing or valid raster/model.
    When: Calling `execution.execute_command(cfg)`.
    Then: Fail fast in preflight on missing inputs and emit GeoTIFF plus
        `prediction_record/v0.1.0` on valid stubbed dispatch.
    '''
    cfg = fixture_configs.make_root_config(tmp_path, command='model-predict')
    with pytest.raises(RuntimeError, match='Preflight validation failed'):
        execution.execute_command(cfg)

    raster_fp = dummy_geotiff_factory(
        filename='scene.tif',
        width=16,
        height=16,
        bands=3,
        crs='EPSG:32617',
        transform=rasterio.transform.from_origin(500000.0, 5200000.0, 10.0, 10.0),
        dtype=numpy.float32,
        nodata=-9999.0,
        descriptions=('red', 'green', 'blue'),
        data_gen_func=lambda shape, _: numpy.full(shape, 2.0, numpy.float32),
    )

    art = artifacts.ArtifactPaths.from_config(cfg)
    ckpt_fp = tmp_path / 'model_best.pt'
    ckpt_fp.write_bytes(b'stub')

    cfg.session.prediction.input_raster = str(raster_fp)
    cfg.session.prediction.checkpoint = str(ckpt_fp)
    cfg.session.prediction.patch_size = 16
    cfg.session.prediction.overlap = 0
    cfg.session.prediction.batch_size = 2
    cfg.session.prediction.use_amp = False
    cfg.session.device = 'cpu'

    with pytest.raises(RuntimeError, match='Prepared schema file not found'):
        execution.execute_command(cfg)

    artifacts.Controller[dict](art.data_preparation.schema).persist({
        'image_array_key': 'image',
        'label_array_key': 'label',
        'image_band_mapping': {'red': 0, 'green': 1, 'blue': 2},
        'image_stats': {
            'band_0': {'current_mean': 1.0, 'std': 1.0},
            'band_1': {'current_mean': 1.0, 'std': 1.0},
            'band_2': {'current_mean': 1.0, 'std': 1.0},
        },
        'label_stats': {'landcover': [4, 6]},
        'heads': {'head_names': ['landcover']},
    })

    monkeypatch.setattr(
        models,
        'build_multihead_unet',
        lambda **_k: _ConstantLandcoverModel(),
    )
    monkeypatch.setattr(
        artifacts,
        'load_checkpoint',
        lambda **_k: {},
    )

    record = execution.execute_command(cfg)
    assert isinstance(record, dict)
    assert record['schema_id'] == artifacts.PREDICTION_RECORD_SCHEMA_ID
    assert record['status'] == 'COMPLETED'
    assert record['model_source'] == 'checkpoint'

    run_paths = artifacts.PredictionPaths.open_run(art.predictions.root, 1)
    assert run_paths.record.is_file()
    assert run_paths.log_file.is_file()
    cls_fp = run_paths.class_map('landcover')
    assert cls_fp.is_file()
    with rasterio.open(cls_fp) as src:
        pred = src.read(1)
        assert pred.shape == (16, 16)
        assert int(pred.min()) == 2 and int(pred.max()) == 2


def test_model_predict_mlflow_v010_fallback_and_domain_guard(
    tmp_path,
    monkeypatch,
    dummy_geotiff_factory,
):
    '''
    Given: Stubbed MLflow pyfunc metadata bundles for `v0.1.0` and
        concat domain-conditioned models.
    When: Running `execution.execute_command(cfg)` for `model-predict`.
    Then: Fall back to `prepared_schema` stats on `v0.1.0` and reject
        concat domain-conditioned models with `NotImplementedError`.
    '''
    raster_fp = dummy_geotiff_factory(
        filename='mlflow_scene.tif',
        width=16,
        height=16,
        bands=1,
        crs='EPSG:32617',
        transform=rasterio.transform.from_origin(500000.0, 5200000.0, 10.0, 10.0),
        dtype=numpy.float32,
        nodata=-9999.0,
        descriptions=('red',),
        data_gen_func=lambda shape, _: numpy.full(shape, 2.0, numpy.float32),
    )

    cfg = fixture_configs.make_root_config(tmp_path, command='model-predict')
    cfg.session.prediction.input_raster = str(raster_fp)
    cfg.session.prediction.model_source = 'mlflow'
    cfg.session.prediction.mlflow_model_uri = 'models:/fake/1'
    cfg.session.prediction.patch_size = 16
    cfg.session.prediction.overlap = 0
    cfg.session.prediction.batch_size = 2
    cfg.session.prediction.use_amp = False
    cfg.session.device = 'cpu'
    art = artifacts.ArtifactPaths.from_config(cfg)
    artifacts.Controller[dict](art.data_preparation.schema).persist({
        'image_band_mapping': {'red': 0},
        'image_stats': {'band_0': {'current_mean': 2.0, 'std': 1.0}},
        'label_stats': {'landcover': [1, 1]},
    })

    v010_meta = {
        'schema_id': 'pyfunc_model_meta/v0.1.0',
        'band_map': {'red': 0},
        'models': {'conditioners': []},
        'domain_ids_num': 0,
        'domain_vec_dim': 0,
    }
    monkeypatch.setattr(
        mlops,
        'load_pyfunc_inference_bundle',
        lambda _uri, device=None: (_ConstantLandcoverModel(), v010_meta),
    )
    record = execution.execute_command(cfg)
    assert record['model_source'] == 'mlflow'
    assert record['lineage']['stats_source'] == 'prepared_schema_fallback'
    assert record['lineage']['meta_schema_id'] == 'pyfunc_model_meta/v0.1.0'

    concat_meta = {
        'schema_id': 'pyfunc_model_meta/v0.2.0',
        'band_map': {'red': 0},
        'models': {'conditioners': ['concat']},
        'domain_ids_num': 3,
        'domain_vec_dim': 4,
    }
    monkeypatch.setattr(
        mlops,
        'load_pyfunc_inference_bundle',
        lambda _uri, device=None: (_ConstantLandcoverModel(), concat_meta),
    )
    with pytest.raises(NotImplementedError, match='concat domain'):
        execution.execute_command(cfg)


# ----- private helpers
class _ConstantLandcoverModel(torch.nn.Module):
    '''Minimal stub returning deterministic logits for `landcover`.'''

    def forward(self, image, ids_domain=None, vec_domain=None):
        '''Return logits favoring class index 1 everywhere.'''
        _ = (ids_domain, vec_domain)
        batch, _, height, width = image.shape
        logits = torch.zeros(
            (batch, 2, height, width),
            dtype=torch.float32,
            device=image.device,
        )
        logits[:, 1, :, :] = 5.0
        return {'landcover': logits}

    def set_active_heads(self, heads):
        '''No-op active-head hook.'''
        _ = heads

    def reset_heads(self):
        '''No-op head reset hook.'''
