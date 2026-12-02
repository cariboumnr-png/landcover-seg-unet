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

'''Boundary unit tests for `landseg.session.engine` subpackages.'''

# standard imports
import dataclasses
import types
import typing
import unittest.mock
# third-party imports
import pytest
import torch
# local imports
import landseg.core as core
import landseg.session.engine as engine_pkg
import landseg.session.engine.batch as batch_pkg
import landseg.session.engine.epoch as epoch_pkg
import landseg.session.engine.optim as optim_pkg
import landseg.session.engine.tasks as tasks_pkg
import landseg.session.engine.tasks.constraints as constraints_pkg
import landseg.session.engine.tasks.loss as loss_pkg
import landseg.session.engine.tasks.loss.primitives as primitives_pkg
import landseg.session.engine.tasks.metrics as metrics_pkg
import landseg.session.engine.tasks.regularization as reg_pkg


# ----- loss primitive boundary tests
def test_focal_loss_reductions_and_ignore():
    '''
    Given: Multi-class logits, targets, and all-ignore target tensors.
    When: Calling `FocalLoss` across reductions and out-of-range labels.
    Then: Return scalar/flat focal losses and reject out-of-range targets.
    '''
    logits = torch.tensor(
        [[[[1.0, 2.0], [3.0, 4.0]], [[4.0, 3.0], [2.0, 1.0]]]]
    )
    targets = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.long)

    focal_mean = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=2.0,
        reduction='mean',
        ignore_index=255,
    )
    focal_sum = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=2.0,
        reduction='sum',
        ignore_index=255,
    )
    focal_none = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=2.0,
        reduction='none',
        ignore_index=255,
    )
    out_mean = focal_mean(logits, targets, masks=None)
    assert out_mean.ndim == 0
    assert focal_sum(logits, targets, masks=None).item() > out_mean.item()
    assert focal_none(logits, targets, masks=None).shape == (4,)

    all_ignore = torch.full((1, 2, 2), 255, dtype=torch.long)
    assert focal_mean(logits, all_ignore, masks=None).item() == 0.0

    bad_targets = torch.tensor([[[0, 2], [0, 0]]], dtype=torch.long)
    with pytest.raises(IndexError, match='target out of range'):
        _ = focal_mean(logits, bad_targets, masks=None)


def test_focal_loss_alpha_gamma_and_masks():
    '''
    Given: Logits/targets with alpha weights, gamma focus, and pixel masks.
    When: Computing `FocalLoss`.
    Then: Apply alpha scaling, gamma focusing, and pixel mask down-weights.
    '''
    focal_none = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=2.0,
        reduction='none',
        ignore_index=255,
    )
    weighted = primitives_pkg.FocalLoss(
        alpha=[0.1, 0.9],
        gamma=2.0,
        reduction='none',
        ignore_index=255,
    )
    logits = torch.zeros((1, 2, 1, 2), dtype=torch.float32)
    targets = torch.tensor([[[0, 1]]], dtype=torch.long)
    w_out = weighted(logits, targets, masks=None)
    u_out = focal_none(logits, targets, masks=None)
    torch.testing.assert_close(w_out[0], u_out[0] * 0.1)
    torch.testing.assert_close(w_out[1], u_out[1] * 0.9)

    mask = torch.tensor([[[True, False]]], dtype=torch.bool)
    base_sum = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=2.0,
        reduction='sum',
        ignore_index=255,
    )
    assert (
        base_sum(logits, targets, masks={0.0: mask}).item()
        < base_sum(logits, targets, masks=None).item()
    )

    ce_mod = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=0.0,
        reduction='none',
        ignore_index=255,
    )
    conf_logits = torch.tensor([[[[3.0, -3.0]], [[-3.0, 3.0]]]])
    conf_targets = torch.tensor([[[0, 0]]], dtype=torch.long)
    ce_out = ce_mod(conf_logits, conf_targets, masks=None)
    fl_out = focal_none(conf_logits, conf_targets, masks=None)
    assert (fl_out[0] / ce_out[0]) < (fl_out[1] / ce_out[1])


@pytest.mark.parametrize(
    ('tensor_case', 'exc', 'match'),
    [
        (
            (
                lambda: torch.randn((1, 2, 3)),
                lambda: torch.zeros((1, 3, 3), dtype=torch.long),
                None,
            ),
            ValueError,
            r'Expected \[B,C,H,W\] logits',
        ),
        (
            (
                lambda: torch.randn((1, 2, 3, 3)),
                lambda: torch.zeros((1, 3), dtype=torch.long),
                None,
            ),
            ValueError,
            r'Expected \[B,H,W\] targets',
        ),
        (
            (
                lambda: torch.randn((1, 2, 3, 3)),
                lambda: torch.zeros((2, 3, 3), dtype=torch.long),
                None,
            ),
            ValueError,
            r'Batch.*logits & targets',
        ),
        (
            (
                lambda: torch.randn((1, 2, 3, 3)),
                lambda: torch.zeros((1, 4, 4), dtype=torch.long),
                None,
            ),
            ValueError,
            r'Spatial.*logits & targets',
        ),
        (
            (
                lambda: torch.randn((1, 2, 3, 3)),
                lambda: torch.zeros((1, 3, 3), dtype=torch.long),
                {'bad': torch.ones((1, 3, 3), dtype=torch.bool)},
            ),
            AssertionError,
            'Invalid mask keys',
        ),
        (
            (
                lambda: torch.randn((1, 2, 3, 3)),
                lambda: torch.zeros((1, 3, 3), dtype=torch.long),
                {0.5: [1, 2, 3]},
            ),
            AssertionError,
            'Invalid mask type',
        ),
        (
            (
                lambda: torch.randn((1, 2, 3, 3)),
                lambda: torch.zeros((1, 3, 3), dtype=torch.long),
                {0.5: torch.ones((2, 2), dtype=torch.bool)},
            ),
            AssertionError,
            '!= ',
        ),
    ],
)
def test_primitive_loss_input_and_mask_validation(tensor_case, exc, match):
    '''
    Given: Invalid logits, target shapes, or malformed mask mappings.
    When: Calling `FocalLoss.forward()`.
    Then: Reject invalid tensors and masks with expected errors.
    '''
    logits_fn, targets_fn, masks = tensor_case
    loss_mod = primitives_pkg.FocalLoss(
        alpha=None,
        gamma=2.0,
        reduction='mean',
        ignore_index=255,
    )
    with pytest.raises(exc, match=match):
        _ = loss_mod(logits_fn(), targets_fn(), masks=masks)


def test_dice_ecological_tv_and_spectral_primitives():
    '''
    Given: Synthetic logits, targets, spectral features, and similarity.
    When: Evaluating Dice, EcologicalSimilarity, TotalVariation, Spectral.
    Then: Return finite bounded scalars and enforce Spectral constraints.
    '''
    logits = torch.randn((1, 3, 4, 4), dtype=torch.float32)
    targets = torch.randint(0, 3, (1, 4, 4), dtype=torch.long)
    features = torch.randn((1, 4, 4, 4), dtype=torch.float32)

    dice = primitives_pkg.DiceLoss(smooth=1.0, ignore_index=255)
    dice_val = dice(logits, targets, masks=None)
    assert dice_val.ndim == 0 and 0.0 <= dice_val.item() <= 1.0
    assert dice(logits, torch.full_like(targets, 255), masks=None) == 0.0

    eco = primitives_pkg.EcologicalSimilarityLoss(
        similarity_matrix=torch.eye(3, dtype=torch.float32),
        ignore_index=255,
    )
    eco_val = eco(logits, targets, masks=None)
    assert eco_val.ndim == 0 and torch.isfinite(eco_val)

    tv = primitives_pkg.TotalVariationLoss(ignore_index=255)
    tv_val = tv(logits, targets, masks=None)
    assert tv_val.ndim == 0 and tv_val.item() >= 0.0

    with pytest.raises(ValueError, match='Neighbourhood must be 4 or 8.'):
        _ = primitives_pkg.SpectralSmoothnessLoss(
            alpha=1.0,
            neighbour=6,
            spectral_bands=None,
            ignore_index=255,
        )

    for nbr in (4, 8):
        spec = primitives_pkg.SpectralSmoothnessLoss(
            alpha=1.0,
            neighbour=nbr,
            spectral_bands=[1, 3],
            ignore_index=255,
        )
        val = spec(logits, targets, masks=None, features=features)
        assert val.ndim == 0 and torch.isfinite(val)

    spec_req = primitives_pkg.SpectralSmoothnessLoss(
        alpha=1.0,
        neighbour=4,
        spectral_bands=None,
        ignore_index=255,
    )
    with pytest.raises(ValueError, match='Features are required'):
        _ = spec_req(logits, targets, masks=None, features=None)
    with pytest.raises(ValueError, match=r'Expected \[B,D,H,W\] features'):
        _ = spec_req(logits, targets, masks=None, features=torch.randn(1, 4, 4))


# ----- composite loss & headlosses builder tests
def test_composite_loss_and_build_headlosses(session_config, mock_hspecs):
    '''
    Given: CompositeLoss config with active, zero, and ecological weights.
    When: Building `CompositeLoss` and `build_headlosses`.
    Then: Aggregate weighted primitives and reject missing eco matrix.
    '''
    loss_cfg = dataclasses.replace(session_config.engine_tasks.loss_configs)
    comp = loss_pkg.CompositeLoss(
        config=loss_cfg,
        ignore_index=255,
        focal_alpha=[1.0, 1.0],
    )
    logits = torch.randn((1, 2, 4, 4), dtype=torch.float32)
    targets = torch.randint(0, 2, (1, 4, 4), dtype=torch.long)
    features = torch.randn((1, 3, 4, 4), dtype=torch.float32)
    total = comp(logits, targets, features=features)
    assert total.ndim == 0 and torch.isfinite(total)

    built = loss_pkg.build_headlosses(
        mock_hspecs,
        config=loss_cfg,
        ignore_index=255,
    )
    assert isinstance(built.as_dict()['head_1'], loss_pkg.CompositeLoss)
    assert isinstance(built.as_dict()['head_2'], loss_pkg.CompositeLoss)

    eco_on = dataclasses.replace(loss_cfg.ecological, weight=1.0)
    eco_cfg = dataclasses.replace(loss_cfg, ecological=eco_on)
    without_eco = loss_pkg.CompositeLoss(
        config=eco_cfg,
        ignore_index=255,
        focal_alpha=[1.0, 1.0],
        ecological_similarity_matrix=None,
    )
    with_eco = loss_pkg.CompositeLoss(
        config=eco_cfg,
        ignore_index=255,
        focal_alpha=[1.0, 1.0],
        ecological_similarity_matrix=torch.eye(2, dtype=torch.float32),
    )
    assert len(with_eco.losses) == len(without_eco.losses) + 1
    assert torch.isfinite(with_eco(logits, targets, features=features))


# ----- constraint compilation & consistency regularizer tests
def test_compile_mtl_constraints_and_regularizer_validation(
    dataspecs,
    session_config,
    mock_constraint,
):
    '''
    Given: Multi-task constraints and regularizer config options.
    When: Compiling constraints and validating `ConsistencyRegularizer`.
    Then: Compile rules against `DataSpecs` and reject invalid configs.
    '''
    rules = [
        mock_constraint(
            name='r1',
            source_head='head_1',
            trigger_val=1,
            target_head='head_2',
            forbidden=[2],
        ),
    ]
    compiled = constraints_pkg.compile_mtl_constraints(rules, dataspecs)
    assert compiled is not None and len(compiled) == 1
    assert compiled[0].name == 'r1'

    bad_cfg = dataclasses.replace(
        session_config.engine_tasks.mtl_reg_configs,
        consistency_reduction='invalid_reduction',
    )
    with pytest.raises(ValueError, match='Invalid reduction'):
        _ = reg_pkg.ConsistencyRegularizer(None, bad_cfg, ignore_index=0)

    dup = [mock_constraint(name='dup'), mock_constraint(name='dup')]
    with pytest.raises(ValueError, match='Duplicated consistency constraints'):
        _ = reg_pkg.ConsistencyRegularizer(
            dup,
            session_config.engine_tasks.mtl_reg_configs,
            ignore_index=0,
        )


@pytest.mark.parametrize(
    ('reduction', 'expected'),
    [
        ('mean', torch.tensor(0.5)),
        ('sum', torch.tensor(1.0)),
        ('none', torch.tensor([0.5])),
    ],
)
def test_consistency_regularizer_reductions(
    session_config,
    mock_constraint,
    reduction,
    expected,
):
    '''
    Given: Uniform two-class logits and active consistency rule.
    When: Evaluating `ConsistencyRegularizer` under each reduction.
    Then: Return expected lambda-scaled penalty and zero on empty inputs.
    '''
    logits = {
        'head_1': torch.ones(1, 2, 1, 2),
        'head_2': torch.ones(1, 2, 1, 2),
    }
    targets = {
        'head_1': torch.zeros(1, 1, 2, dtype=torch.long),
        'head_2': torch.zeros(1, 1, 2, dtype=torch.long),
    }
    reg_cfg = dataclasses.replace(
        session_config.engine_tasks.mtl_reg_configs,
        consistency_lambda=2.0,
        consistency_reduction=reduction,
    )
    reg = reg_pkg.ConsistencyRegularizer(
        [mock_constraint(trigger_val=1, forbidden=[1])],
        reg_cfg,
        ignore_index=255,
    )
    torch.testing.assert_close(reg(logits, targets), expected)
    empty_res = reg({}, {})
    assert empty_res.numel() == 0 or empty_res.item() == 0.0


def test_consistency_regularizer_by_constraint_and_validation(
    session_config,
    mock_constraint,
):
    '''
    Given: Named constraints, unit logits, and batch-mismatched tensors.
    When: Calling `by_constraint` and `forward` on invalid shapes.
    Then: Return unscaled per-rule means and reject batch mismatches.
    '''
    reg_cfg = dataclasses.replace(
        session_config.engine_tasks.mtl_reg_configs,
        consistency_lambda=10.0,
    )
    pair_reg = reg_pkg.ConsistencyRegularizer(
        [
            mock_constraint(name='rule_1', trigger_val=0, forbidden=[1]),
            mock_constraint(name='rule_2', trigger_val=1, forbidden=[0]),
        ],
        reg_cfg,
        ignore_index=255,
    )
    unit_logits = {
        'head_1': torch.ones(1, 2, 1, 1),
        'head_2': torch.ones(1, 2, 1, 1),
    }
    unit_targets = {
        'head_1': torch.zeros(1, 1, 1, dtype=torch.long),
        'head_2': torch.zeros(1, 1, 1, dtype=torch.long),
    }
    by_rule = pair_reg.by_constraint(unit_logits, unit_targets)
    torch.testing.assert_close(by_rule['rule_1'], torch.tensor(0.25))
    torch.testing.assert_close(by_rule['rule_2'], torch.tensor(0.25))

    bad_logits = {
        'head_1': torch.ones(2, 3, 4, 4),
        'head_2': torch.ones(3, 3, 4, 4),
    }
    bad_targets = {
        'head_1': torch.zeros(2, 4, 4, dtype=torch.long),
        'head_2': torch.zeros(3, 4, 4, dtype=torch.long),
    }
    with pytest.raises(ValueError, match='mismatched batches'):
        _ = pair_reg(bad_logits, bad_targets)


# ----- segmentation & diagnostic metrics tests
def test_confusion_matrix_and_mtl_metrics_aggregator(
    mock_hspecs,
    mock_constraint,
):
    '''
    Given: Multi-head predictions and targets with ignore_index and rules.
    When: Updating `ConfusionMatrix`, `build_headmetrics`, `MTLMetricsAggregator`.
    Then: Compute expected IoU, GEM exact match, and rule violations.
    '''
    hmetrics = metrics_pkg.build_headmetrics(mock_hspecs, ignore_index=255)
    assert 'head_1' in hmetrics.as_dict() and 'head_2' in hmetrics.as_dict()

    cm = metrics_pkg.ConfusionMatrix(
        num_classes=2,
        ignore_index=255,
        parent_class_1b=None,
        exclude_class_1b=None,
    )
    logits = torch.tensor([[[[10.0, -10.0, 10.0]], [[-10.0, 10.0, -10.0]]]])
    targets = torch.tensor([[[1, 2, 255]]], dtype=torch.long)
    cm.update(preds=logits, targets=targets)
    assert cm.compute().mean == pytest.approx(1.0)
    cm.reset(device='cpu')
    assert cm.compute().mean == pytest.approx(0.0)

    cons = mock_constraint(
        name='rule1',
        source_head='head_a',
        trigger_val=1,
        target_head='head_b',
        forbidden=[2],
    )
    agg = metrics_pkg.MTLMetricsAggregator([cons], ignore_index=255)
    agg.update({}, {})
    assert agg.gem_samples == 0

    agg.update(
        {'head_a': torch.tensor([[1, 1]]), 'head_b': torch.tensor([[2, 1]])},
        {'head_a': torch.tensor([[1, 1]]), 'head_b': torch.tensor([[2, 2]])},
    )
    assert agg.gem_hits == 1
    assert agg.gem_samples == 2
    assert agg.violations['rule1'].samples == 2
    assert agg.violations['rule1'].hits >= 1


# ----- task builder tests
def test_build_engine_tasks_valid_and_invalid_alpha(
    dataspecs,
    session_config,
    mock_constraint,
):
    '''
    Given: `DataSpecs` and `TasksConfig` with valid/invalid class weighting.
    When: Calling `build_engine_tasks`.
    Then: Assemble `EngineTasks` and reject bad `alpha_fn` or missing beta.
    '''
    cfg = dataclasses.replace(
        session_config.engine_tasks,
        mtl_constraints=[mock_constraint()],
    )
    built = tasks_pkg.build_engine_tasks(dataspecs, cfg)
    assert isinstance(built, tasks_pkg.EngineTasks)
    assert built.multihead_regularization.constraints is not None
    assert len(built.multihead_regularization.constraints) == 1

    bad_fn = dataclasses.replace(cfg, alpha_fn='invalid_fn')
    with pytest.raises(ValueError, match='Invalid class weights function'):
        _ = tasks_pkg.build_engine_tasks(dataspecs, bad_fn)

    no_beta = dataclasses.replace(cfg, alpha_fn='effective_n', en_beta=None)
    with pytest.raises(ValueError, match='Beta parameter missing'):
        _ = tasks_pkg.build_engine_tasks(dataspecs, no_beta)


# ----- optimization & scheduler lifecycle tests
def test_optimization_and_build_optimization(mock_model, session_config):
    '''
    Given: Model parameters and optimizer/scheduler configs.
    When: Building `Optimization`, stepping, and calling `reconfigure`.
    Then: Construct optimizers/schedulers cleanly and update LR/schedules.
    '''
    opt_wrap = optim_pkg.build_optimization(
        mock_model,
        session_config.engine_optim,
    )
    assert isinstance(opt_wrap.optimizer, torch.optim.AdamW)
    assert opt_wrap.scheduler is not None

    initial_lr = opt_wrap.lrs[0]
    opt_wrap.step_optimizer()
    opt_wrap.step_scheduler()
    assert opt_wrap.lrs[0] != initial_lr

    opt_wrap.reconfigure(lr=5e-4, sched_args={'T_max': 20})
    assert opt_wrap.lrs == [5e-4]
    assert getattr(opt_wrap.scheduler, 'T_max') == 20

    opt_wrap.reconfigure(disable_scheduler=True)
    assert opt_wrap.scheduler is None

    no_sched_cfg = dataclasses.replace(
        session_config.engine_optim,
        opt_cls='SGD',
        sched_cls=None,
        sched_args={},
        grad_clip_norm=1.0,
    )
    sgd_wrap = optim_pkg.build_optimization(mock_model, no_sched_cfg)
    assert isinstance(sgd_wrap.optimizer, torch.optim.SGD)
    assert sgd_wrap.grad_clip_norm == 1.0
    sgd_wrap.reconfigure()
    with pytest.raises(ValueError, match='Scheduler configuration incomplete'):
        sgd_wrap.reconfigure(sched_args={'T_max': 10})

    bad_opt = dataclasses.replace(no_sched_cfg, opt_cls='UnknownOpt')
    with pytest.raises(ValueError):
        _ = optim_pkg.build_optimization(mock_model, bad_opt)


# ----- batch engine, epoch runner, policies, and engine builder tests
def test_batch_engine_train_validate_and_infer(
    mock_runtime,
    mock_hspecs,
    mock_hlosses,
    mock_hmetrics,
):
    '''
    Given: `BatchEngine` initialized inside `mock_runtime`.
    When: Running train, validate, and labeled/unlabeled infer batches.
    Then: Populate `batch_out` and `infer_out` and reject unknown heads.
    '''
    be = mock_runtime.engine
    assert isinstance(be, batch_pkg.BatchEngine)
    be.state.heads.active_heads = ['head_1']
    be.state.heads.active_hspecs = {'head_1': mock_hspecs['head_1']}
    be.state.heads.active_hloss = {'head_1': mock_hlosses['head_1']}
    be.state.heads.active_hmetrics = {'head_1': mock_hmetrics['head_1']}
    be.model.set_active_heads(['head_1'])

    x = torch.randn(1, 4, 32, 32)
    y = torch.ones(1, 1, 32, 32, dtype=torch.long)
    be.state.batch_cxt.refresh(bidx=1, batch=(x, y, {'ids': torch.tensor([0])}))
    be.run_train_batch()
    assert 'head_1' in be.state.batch_out.preds
    assert 'head_1' in be.state.batch_out.head_losses
    assert torch.isfinite(be.state.batch_out.total_objective)

    be.state.batch_cxt.refresh(bidx=1, batch=(x, y, {}))
    be.run_validate_batch()
    assert 'head_1' in be.state.batch_out.preds

    be.state.batch_cxt.refresh(bidx=1, batch=(x, y, {}))
    be.run_infer_batch()
    assert (0, 0) in be.state.infer_out.inputs
    assert (0, 0) in be.state.infer_out.labels['head_1']

    be.state.infer_out.clear()
    be.state.batch_cxt.refresh(
        bidx=1,
        batch=(x, torch.empty(1, 0, dtype=torch.long), {}),
    )
    be.run_infer_batch()
    assert (0, 0) in be.state.infer_out.preds['head_1']
    assert be.state.infer_out.labels == {}

    be.state.heads.active_heads = ['unknown_head']
    be.state.batch_cxt.refresh(bidx=1, batch=(x, y, {}))
    with pytest.raises(KeyError, match='Active heads not found'):
        be.run_train_batch()


def test_trainer_and_skipped_steps_guard(mock_trainer, mock_dataloaders):
    '''
    Given: `MultiHeadTrainer` with GradScaler scale mocks.
    When: Training an epoch normally vs skipping 5 consecutive steps.
    Then: Advance epoch/step counters, or halt after 5 consecutive skips.
    '''
    mock_trainer.set_head_state(active_heads=['head_1'], frozen_heads=['head_2'])
    res = mock_trainer.train_one_epoch(epoch=1)
    assert isinstance(res, core.TrainStepResults)
    assert mock_trainer.state.progress.epoch == 1
    assert mock_trainer.state.progress.global_step == 1

    single_batch = next(iter(mock_dataloaders.train))
    mock_trainer.dataloaders = dataclasses.replace(
        mock_dataloaders,
        train=[single_batch] * 6,
    )
    scales = [64.0, 32.0, 32.0, 16.0, 16.0, 8.0, 8.0, 4.0, 4.0, 2.0]
    with unittest.mock.patch.object(
        mock_trainer.state.optim.scaler,
        'get_scale',
        side_effect=scales,
    ):
        with pytest.raises(RuntimeError, match='consecutive batches'):
            mock_trainer.train_one_epoch(epoch=2)

    mock_trainer.reset_head_state()
    assert mock_trainer.state.heads.active_heads is None


def test_evaluator_validate_skip_and_infer(mock_evaluator):
    '''
    Given: `MultiHeadEvaluator` with `val_every=2` and `infer_every=1`.
    When: Running `validate` on skipped/active epochs and `infer`.
    Then: Return None when skipped, otherwise stitch predictions/metrics.
    '''
    mock_evaluator.val_every = 2
    mock_evaluator.set_head_state(active_heads=['head_1'])
    assert mock_evaluator.validate(epoch=1) is None

    val_res = mock_evaluator.validate(epoch=2)
    assert isinstance(val_res, core.ValStepResults)
    assert 'head_1' in val_res.head_metrics

    infer_res = mock_evaluator.infer(epoch=1)
    assert isinstance(infer_res, core.InferStepResults)
    assert infer_res.infer_inputs is not None
    assert infer_res.infer_preds is not None
    assert infer_res.infer_inputs.shape == (4, 256, 256)
    assert 'head_1' in infer_res.infer_preds


@pytest.mark.parametrize(
    'mode_flags',
    [
        ('train_eval', True, True, True),
        ('train_only', True, False, False),
        ('eval_only', False, True, False),
    ],
)
def test_build_epoch_runner_and_execute_modes(
    mock_runtime,
    mock_dataloaders,
    mock_dispatcher,
    session_config,
    mode_flags,
):
    '''
    Given: Runtime, dataloaders, and dispatcher for each runner mode.
    When: Building `EpochRunner` and executing `run_epoch(1)`.
    Then: Populate trainer/evaluator and return matching step results.
    '''
    mode, has_train, has_val, has_infer = mode_flags
    ctx = epoch_pkg.EpochRunnerContext(
        runtime=mock_runtime,
        dataloaders=mock_dataloaders,
        dispatcher=mock_dispatcher,
    )
    runner = epoch_pkg.build_epoch_runner(
        ctx,
        session_config.engine_schedule,
        mode=mode,
    )
    runner.set_head_state(active_heads=['head_1'])
    out = runner.run_epoch(epoch=1)
    assert isinstance(out, core.SessionStepResults)
    assert (out.training is not None) is has_train
    assert (out.validation is not None) is has_val
    assert (out.inference is not None) is has_infer

    runner.reset_head_state()
    if runner.trainer is not None:
        assert runner.trainer.state.heads.active_heads is None
    if runner.evaluator is not None:
        assert runner.evaluator.state.heads.active_heads is None


def test_epoch_runner_missing_trainer(mock_evaluator):
    '''
    Given: `EpochRunner` configured for `train_eval` without a trainer.
    When: Querying `training_batch_count` and calling `run_epoch`.
    Then: Report 0 batches and raise `ValueError` for missing trainer.
    '''
    broken = epoch_pkg.EpochRunner(
        mode='train_eval',
        trainer=None,  # type: ignore[arg-type]
        evaluator=mock_evaluator,
    )
    assert broken.training_batch_count == 0
    with pytest.raises(ValueError, match='Missing trainer'):
        broken.run_epoch(epoch=1)


def test_build_engine_validation_and_success(
    dataspecs,
    mock_model,
    mock_dataloaders,
    mock_dispatcher,
    session_config,
):
    '''
    Given: Compatible vs indivisible `spatial_divisor` model settings.
    When: Calling `build_engine`.
    Then: Reject indivisible patch sizes and otherwise return `EpochRunner`.
    '''
    bad_model = types.SimpleNamespace(
        spatial_divisor=18,
        parameters=mock_model.parameters,
        to=lambda d: bad_model,
    )
    bad_ctx = engine_pkg.EngineContext(
        dataspecs=dataspecs,
        model=typing.cast(core.MultiheadModelLike, bad_model),
        dataloaders=mock_dataloaders,
        dispatcher=mock_dispatcher,
    )
    with pytest.raises(ValueError, match='Invalid patch dimension'):
        engine_pkg.build_engine(
            bad_ctx,
            session_config.engine,
            mode='train_eval',
            eval_dataset='val',
            device='cpu',
        )

    good_ctx = engine_pkg.EngineContext(
        dataspecs=dataspecs,
        model=mock_model,
        dataloaders=mock_dataloaders,
        dispatcher=mock_dispatcher,
    )
    ok_runner = engine_pkg.build_engine(
        good_ctx,
        session_config.engine,
        mode='train_eval',
        eval_dataset='val',
        device='cpu',
    )
    assert isinstance(ok_runner, engine_pkg.EpochRunner)
    assert ok_runner.trainer is not None and ok_runner.evaluator is not None
