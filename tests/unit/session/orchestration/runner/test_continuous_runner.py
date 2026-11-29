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

'''Unit tests for continuous training runner (runner/continuous.py).'''

# standard imports
import pathlib
# third-party imports
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.session as session
import landseg.session.orchestration.runner.continuous as continuous_mod


def test_continuous_runner_initialization(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher,
    session_config
):
    '''
    Given: Valid epoch runner, base config, and dispatcher.
    When: Instantiating `ContinuousRunner`.
    Then: Runner is properly initialized with given phase.
    '''
    phase = session_config.orchestration.single_phase
    phase.num_epochs = 2

    runner = continuous_mod.ContinuousRunner(
        phase=phase,
        epoch_runner=mock_epoch_engine,
        base_config=mock_runner_config,
        dispatcher=mock_dispatcher
    )

    assert runner.phase is phase
    assert runner.epoch_runner is mock_epoch_engine


def test_continuous_runner_run_generator(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher,
    session_config,
    mocker
):
    '''
    Given: ContinuousRunner with 2-epoch phase.
    When: Iterating over generator returned by `run()`.
    Then: Yield `TrainingStep` per epoch plus final terminal step.
    '''
    mock_save = mocker.patch(
        'landseg.artifacts.save_checkpoint',
        autospec=True
    )
    on_end = mocker.spy(mock_dispatcher, 'on_session_end')
    phase = session_config.orchestration.single_phase
    phase.num_epochs = 2

    runner = continuous_mod.ContinuousRunner(
        phase=phase,
        epoch_runner=mock_epoch_engine,
        base_config=mock_runner_config,
        dispatcher=mock_dispatcher
    )

    steps = list(runner.run())

    assert len(steps) == 2
    assert steps[0].epoch_in_phase == 1
    assert steps[1].epoch_in_phase == 2
    assert steps[1].is_run_end is True

    # assert on_session_end dispatched cleanly with COMPLETED
    assert on_end.call_count == 1
    assert runner.terminal_status == 'COMPLETED'
    assert on_end.call_args.kwargs.get('status') == 'COMPLETED'

    # assert checkpoint recorded valid metric for epoch 1
    first_ckpt_meta = mock_save.call_args_list[0].kwargs['ckpt_meta']
    assert first_ckpt_meta['metric'] != -float('inf')
    assert first_ckpt_meta['metric'] == steps[0].val_metrics_value

    # assert checkpoint catalog populated with completed phase
    ctrl_cat = mock_runner_config.artifacts_paths.checkpoint_catalog
    assert ctrl_cat.is_file()
    raw_cat = artifacts.Controller[dict](ctrl_cat).fetch()
    assert raw_cat['policy'] == 'last_phase_best'
    assert raw_cat['phases'][phase.name]['completed'] is True
    assert raw_cat['phases'][phase.name]['last_epoch'] == 2


def test_continuous_runner_execute(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher,
    session_config,
    mocker
):
    '''
    Given: ContinuousRunner configured for single phase execution.
    When: Calling `execute()`.
    Then: Persist step results envelope and return final target metric.
    '''
    mocker.patch('landseg.artifacts.save_checkpoint', autospec=True)

    phase = session_config.orchestration.single_phase
    phase.num_epochs = 1

    runner = continuous_mod.ContinuousRunner(
        phase=phase,
        epoch_runner=mock_epoch_engine,
        base_config=mock_runner_config,
        dispatcher=mock_dispatcher
    )

    metric = runner.execute()

    assert isinstance(metric, float)
    step_payload = artifacts.Controller[dict](
        mock_runner_config.artifacts_paths.step_results
    ).fetch()
    assert step_payload['schema_id'] == 'step_results/v0.1.0'
    assert step_payload['status'] == 'COMPLETED'
    assert len(step_payload['steps']) == 1


def test_continuous_runner_execute_returns_catalog_best_not_last_epoch(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher,
    session_config,
    mocker,
):
    '''
    Given: A 2-epoch run whose epoch 1 beats epoch 2 (`0.85` vs `0.62`).
    When: Executing `ContinuousRunner.execute()` with saved checkpoints.
    Then: Return `0.85` from `CheckpointCatalog.final` and match
        `RunRecord.selection_metric_value` rather than the last epoch.
    '''
    mock_runner_config.artifacts_paths.init_pipeline_folders()
    mock_runner_config.run_record_identity = session.RunRecord.build_identity(
        config_dict={'session': {'seed': 42}},
        seed=42,
        deterministic=False,
        environment={'device': 'cpu'},
        framework={
            'landseg_version': 'v0.6.0',
            'git_commit': 'abc',
            'git_dirty': False,
        },
        started_at='2026-01-01T00:00:00',
    )

    mocker.patch(
        'landseg.artifacts.save_checkpoint',
        side_effect=lambda **kw: pathlib.Path(kw['fpath']).write_bytes(b'pt'),
    )

    scores = {1: 0.85, 2: 0.62}

    def fake_run_epoch(epoch: int) -> core.SessionStepResults:
        mock_epoch_engine.trainer.state.progress.epoch = epoch
        mock_epoch_engine.trainer.state.progress.global_step = epoch
        val = core.ValStepResults(
            head_metrics={
                'landcover': core.AccumulatedMetrics(mean=scores[epoch])
            }
        )
        return core.SessionStepResults(
            training=core.TrainStepResults(total_objective=0.1),
            validation=val,
        )

    mocker.patch.object(
        mock_epoch_engine,
        'run_epoch',
        side_effect=fake_run_epoch,
    )

    phase = session_config.orchestration.single_phase
    phase.num_epochs = 2

    runner = continuous_mod.ContinuousRunner(
        phase=phase,
        epoch_runner=mock_epoch_engine,
        base_config=mock_runner_config,
        dispatcher=mock_dispatcher,
    )

    metric = runner.execute()
    rec = session.RunRecord.from_run(mock_runner_config.artifacts_paths)
    assert metric == pytest.approx(0.85)
    assert rec.selection_metric_value == pytest.approx(0.85)
