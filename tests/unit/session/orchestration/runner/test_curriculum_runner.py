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

'''Unit tests for curriculum training runner (runner/curriculum.py).'''

# local imports
import landseg.artifacts as artifacts
import landseg.configs.schema.session.orchestration as orch_sec
import landseg.session.orchestration.runner.curriculum as curriculum_mod


def test_curriculum_runner_initialization(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher
):
    '''
    Given: Sequence of curriculum training phases.
    When: Instantiating `CurriculumRunner`.
    Then: Store curriculum phases and initialize global epoch tracker.
    '''
    phases = [
        orch_sec.PhaseConfig(name='phase_1', num_epochs=2),
        orch_sec.PhaseConfig(name='phase_2', num_epochs=2)
    ]

    runner = curriculum_mod.CurriculumRunner(
        training_phases=phases,
        epoch_runner=mock_epoch_engine,
        base_config=mock_runner_config,
        dispatcher=mock_dispatcher
    )

    assert len(runner.phases) == 2
    assert runner.phases[0].name == 'phase_1'


def test_curriculum_runner_run_generator(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher,
    mocker
):
    '''
    Given: CurriculumRunner with 2 sequential phases of 1 epoch each.
    When: Iterating over generator returned by `run()`.
    Then: Execute phases in sequence and yield steps per epoch.
    '''
    mocker.patch('landseg.artifacts.save_checkpoint', autospec=True)
    on_end = mocker.spy(mock_dispatcher, 'on_session_end')

    phases = [
        orch_sec.PhaseConfig(name='phase_1', num_epochs=1),
        orch_sec.PhaseConfig(name='phase_2', num_epochs=1)
    ]

    runner = curriculum_mod.CurriculumRunner(
        training_phases=phases,
        epoch_runner=mock_epoch_engine,
        base_config=mock_runner_config,
        dispatcher=mock_dispatcher
    )

    steps = list(runner.run())

    assert len(steps) == 2
    assert steps[0].phase_name == 'phase_1'
    assert steps[0].global_epoch == 1
    assert steps[1].phase_name == 'phase_2'
    assert steps[1].global_epoch == 2
    assert steps[1].is_run_end is True
    assert on_end.call_count == 1
    assert runner.terminal_status == 'COMPLETED'
    assert on_end.call_args.kwargs.get('status') == 'COMPLETED'

    cat_fp = mock_runner_config.artifacts_paths.checkpoint_catalog
    assert cat_fp.is_file()
    raw_cat = artifacts.Controller[dict](cat_fp).fetch()
    assert list(raw_cat['phases'].keys()) == ['phase_1', 'phase_2']
    assert raw_cat['phases']['phase_1']['completed'] is True
    assert raw_cat['phases']['phase_2']['completed'] is True


def test_curriculum_runner_execute(
    mock_epoch_engine,
    mock_runner_config,
    mock_dispatcher,
    mocker
):
    '''
    Given: CurriculumRunner with curriculum phases.
    When: Calling `execute()`.
    Then: Persist step results envelope and return final target metric.
    '''
    mocker.patch('landseg.artifacts.save_checkpoint', autospec=True)

    phases = [orch_sec.PhaseConfig(name='phase_1', num_epochs=1)]

    runner = curriculum_mod.CurriculumRunner(
        training_phases=phases,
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
