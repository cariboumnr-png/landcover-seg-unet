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

'''Unit tests for model evaluation execution pipeline.'''

# pylint: disable=protected-access

# standard imports
import typing
# third-party imports
import omegaconf
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution.pipelines.model_evaluate as eval_pipeline


# ----- `ModelEvaluation` configuration validation tests
def test_evaluate_invalid_split_raises_value_error(tmp_path):
    '''
    Given: A RootConfig with an invalid evaluation split.
    When: `config.session.evaluation.validate()` is called.
    Then: Raise a ConfigValidationError.
    '''
    chk_file = tmp_path / 'chk.pt'
    chk_file.write_text('dummy', encoding='utf-8')

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = tmp_path
    schema.session.evaluation.checkpoint = chk_file
    schema.session.evaluation.split = 'invalid'

    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema)
    )

    with pytest.raises(configs.schema.base.ConfigValidationError):
        config.session.evaluation.validate()


def test_evaluate_validate_missing_checkpoint(tmp_path):
    '''
    Given: Evaluation configuration with non-existent checkpoint path.
    When: Calling `_validate()` on `ModelEvaluation`.
    Then: Raise a RuntimeError indicating missing checkpoint.
    '''
    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = tmp_path
    schema.session.evaluation.checkpoint = str(tmp_path / 'missing.pt')
    schema.session.evaluation.split = 'val'

    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema)
    )
    pipeline = eval_pipeline.ModelEvaluation(config)
    with pytest.raises(RuntimeError, match='Checkpoint file not found'):
        pipeline._validate()


def test_evaluate_validate_missing_prep_report(tmp_path):
    '''
    Given: Evaluation configuration without upstream preparation report.
    When: Calling `validate` on `ModelEvaluation`.
    Then: Raise a RuntimeError indicating missing preparation report.
    '''
    chk_file = tmp_path / 'chk.pt'
    chk_file.write_text('dummy', encoding='utf-8')

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = tmp_path
    schema.data.preparation.output_dpath = tmp_path / 'prep'
    schema.session.evaluation.checkpoint = chk_file
    schema.session.evaluation.split = 'val'

    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema)
    )
    pipeline = eval_pipeline.ModelEvaluation(config)
    with pytest.raises(RuntimeError, match='Upstream pipeline "data-prepare"'):
        pipeline._validate()


# ----- `ModelEvaluation` execution and lifecycle tests
def test_evaluate_pipeline_success(tmp_path, mocker):
    '''
    Given: A valid RootConfig and mock session runner.
    When: `ModelEvaluation.run` is called.
    Then: Execute evaluation and persist evaluation metrics artifact.
    '''
    exp_root = tmp_path / 'exp'
    chk_file = tmp_path / 'chk.pt'
    chk_file.write_text('dummy', encoding='utf-8')

    prep_root = tmp_path / 'prep'
    prep_paths = artifacts.PreparationPaths(root=prep_root)
    artifacts.Controller[dict](prep_paths.report).persist({'status': 'SUCCESS'})

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = exp_root
    schema.data.preparation.output_dpath = prep_root
    schema.session.evaluation.checkpoint = chk_file
    schema.session.evaluation.split = 'val'

    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema)
    )

    mock_metric = mocker.Mock(as_dict={'iou': 0.85})
    mock_runner = mocker.Mock()
    mock_runner.run_epoch.return_value = mocker.Mock(
        validation=mocker.Mock(head_metrics={'head_1': mock_metric}),
        target_metrics=0.85,
    )

    mocker.patch.object(
        eval_pipeline.ModelEvaluation,
        'build_session_runner',
        return_value=mock_runner,
    )
    mock_load_ckpt = mocker.patch.object(
        eval_pipeline.artifacts,
        'load_checkpoint',
    )

    target_metric = eval_pipeline.ModelEvaluation(config).run()

    mock_load_ckpt.assert_called_once_with(
        model=mock_runner.evaluator.model,
        fpath=str(chk_file),
        map_device=mock_runner.evaluator.device,
    )
    mock_runner.set_head_state.assert_called_once()
    assert target_metric == 0.85
    eval_fpath = exp_root / 'results' / 'run_0001' / 'evaluation.json'
    assert eval_fpath.exists()
    assert artifacts.Controller[dict](eval_fpath).fetch() == {
        'head_1': {'iou': 0.85}
    }

    report_fpath = exp_root / 'results' / 'run_0001' / 'report.json'
    assert report_fpath.exists()
    report = artifacts.Controller[dict](report_fpath).fetch()
    assert report
    assert report['status'] == 'SUCCESS'
    assert report['results'] == {'final': 0.85}


def test_evaluate_pipeline_loads_checkpoint_weights_and_mtl_metrics(
    tmp_path,
    mocker,
):
    '''
    Given: Saved PyTorch checkpoint and freshly initialized eval model.
    When: `ModelEvaluation.run` executes.
    Then: Load checkpoint weights into `runner.evaluator.model` before
        `run_epoch(0)` and persist `mtl_metrics` and `target_metrics`.
    '''
    exp_root = tmp_path / 'exp_ckpt'
    prep_root = tmp_path / 'prep_ckpt'
    artifacts.Controller[dict](
        artifacts.PreparationPaths(root=prep_root).report
    ).persist({'status': 'SUCCESS'})

    chk_file, eval_model = _create_saved_test_checkpoint(tmp_path)
    observed_weights: list[torch.Tensor] = []

    def fake_run_epoch(_epoch: int) -> core.SessionStepResults:
        observed_weights.append(eval_model.weight.detach().clone())
        return core.SessionStepResults(
            validation=core.ValStepResults(
                head_metrics={
                    'h1': core.AccumulatedMetrics(mean=0.60),
                    'h2': core.AccumulatedMetrics(mean=0.80),
                },
                mtl_metrics={'gem': 0.69},
            )
        )

    mock_runner = mocker.Mock()
    mock_runner.evaluator.model = eval_model
    mock_runner.evaluator.device = 'cpu'
    mock_runner.run_epoch.side_effect = fake_run_epoch
    mocker.patch.object(
        eval_pipeline.ModelEvaluation,
        'build_session_runner',
        return_value=mock_runner,
    )

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = exp_root
    schema.data.preparation.output_dpath = prep_root
    schema.session.evaluation.checkpoint = chk_file
    schema.session.evaluation.split = 'test'
    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )

    target_metric = eval_pipeline.ModelEvaluation(config).run()

    assert len(observed_weights) == 1
    assert torch.allclose(
        observed_weights[0],
        torch.full_like(eval_model.weight, 3.25),
    )
    assert torch.allclose(
        eval_model.bias,
        torch.full_like(eval_model.bias, 1.5),
    )
    assert target_metric == pytest.approx(0.70)
    persisted = artifacts.Controller[dict](
        exp_root / 'results' / 'run_0001' / 'evaluation.json'
    ).fetch()
    assert persisted is not None
    assert persisted['mtl_metrics'] == {'gem': pytest.approx(0.69)}
    assert persisted['target_metrics']['iou'] == pytest.approx(0.70)
    assert persisted['target_metrics']['gem'] == pytest.approx(0.69)


def test_evaluate_pipeline_failure(tmp_path, mocker):
    '''
    Given: Evaluation pipeline where the runner fails.
    When: `ModelEvaluation.run` is called.
    Then: Re-raise exception and mark report status as FAILED.
    '''
    exp_root = tmp_path / 'exp'
    chk_file = tmp_path / 'chk.pt'
    chk_file.write_text('dummy', encoding='utf-8')

    prep_root = tmp_path / 'prep'
    prep_paths = artifacts.PreparationPaths(root=prep_root)
    artifacts.Controller[dict](prep_paths.report).persist({'status': 'SUCCESS'})

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = exp_root
    schema.data.preparation.output_dpath = prep_root
    schema.session.evaluation.checkpoint = chk_file
    schema.session.evaluation.split = 'val'

    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema)
    )

    mock_runner = mocker.Mock()
    mock_runner.run_epoch.side_effect = RuntimeError('evaluation error')
    mocker.patch.object(
        eval_pipeline.ModelEvaluation,
        'build_session_runner',
        return_value=mock_runner,
    )
    mocker.patch.object(eval_pipeline.artifacts, 'load_checkpoint')

    pipeline = eval_pipeline.ModelEvaluation(config)
    with pytest.raises(RuntimeError, match='evaluation error'):
        pipeline.run()

    report_fpath = exp_root / 'results' / 'run_0001' / 'report.json'
    assert report_fpath.exists()
    report = artifacts.Controller[dict](report_fpath).fetch()
    assert report
    assert report['status'] == 'FAILED'


def test_evaluate_build_context_empty_split_raises(tmp_path, mocker, dataspecs):
    '''
    Given: DataSpecs whose evaluation split is empty.
    When: `_build_context` is executed by ModelEvaluation.
    Then: Raise RuntimeError indicating split has no blocks.
    '''
    prep_root = tmp_path / 'prep'
    prep_paths = artifacts.PreparationPaths(root=prep_root)
    artifacts.Controller[dict](prep_paths.report).persist({'status': 'SUCCESS'})

    chk_file = tmp_path / 'chk.pt'
    chk_file.write_text('dummy', encoding='utf-8')

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = tmp_path / 'exp'
    schema.data.preparation.output_dpath = prep_root
    schema.session.evaluation.checkpoint = chk_file
    schema.session.evaluation.split = 'test'

    # simulate empty test split
    dataspecs.splits.test.clear()
    mocker.patch.object(
        eval_pipeline.geopipe,
        'build_dataspec',
        return_value=dataspecs,
    )

    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema)
    )
    pipeline = eval_pipeline.ModelEvaluation(config)
    with pytest.raises(RuntimeError, match='has no blocks in prepared dataset'):
        pipeline._build_context()


def test_compute_target_metrics_derives_gem_for_single_head():
    '''
    Given: Single-head `SessionStepResults` with a confusion matrix and
        no `mtl_metrics`.
    When: Calling `_compute_target_metrics`.
    Then: Populate both `'iou'` and exact-pixel-match `'gem'` targets.
    '''
    val = eval_pipeline.core.ValStepResults(
        head_metrics={
            'landcover': eval_pipeline.core.AccumulatedMetrics(
                cmatrix=[[8, 2], [1, 9]],
                mean=0.72,
            )
        },
        mtl_metrics={},
    )
    step = eval_pipeline.core.SessionStepResults(validation=val)
    targets = eval_pipeline._compute_target_metrics(  # pylint: disable=protected-access
        step,
        mtl_metrics={},
        monitor_metric='iou',
        track_heads=None,
    )
    assert targets['iou'] == pytest.approx(0.72)
    assert targets['gem'] == pytest.approx(17.0 / 20.0)


# ----- private helpers
def _create_saved_test_checkpoint(tmp_path) -> tuple[typing.Any, typing.Any]:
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
