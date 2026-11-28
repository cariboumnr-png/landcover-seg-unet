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

'''Unit tests for callback dispatcher and builder.'''

# third-party imports
import pytest
# local imports
import landseg.core as core
import landseg.session.instrumentation.builder as builder_mod
import landseg.session.instrumentation.callbacks.base as cb_base
import landseg.session.instrumentation.callbacks.dispatcher as disp_mod


# ----- mock callback helper
class MockCallback(cb_base.BaseCallback):
    '''Mock callback tracking event invocations.'''

    def __init__(self):
        super().__init__()
        self.calls: list[str] = []

    def on_batch_begin(self, action: str, bidx: int) -> None:
        _ = action, bidx
        self.calls.append('on_batch_begin')

    def on_session_step_begin(self) -> None:
        self.calls.append('on_session_step_begin')

    def on_epoch_begin(self, epoch: int) -> None:
        _ = epoch
        self.calls.append('on_epoch_begin')

    def on_train_policy_begin(self) -> None:
        self.calls.append('on_train_policy_begin')

    def on_val_policy_begin(self) -> None:
        self.calls.append('on_val_policy_begin')

    def on_infer_policy_begin(self) -> None:
        self.calls.append('on_infer_policy_begin')

    def on_val_batch_end(self) -> None:
        self.calls.append('on_val_batch_end')

    def on_infer_batch_end(self) -> None:
        self.calls.append('on_infer_batch_end')

    def on_epoch_end(self, epoch: int) -> None:
        _ = epoch
        self.calls.append('on_epoch_end')

    def on_train_policy_end(self, results: core.TrainStepResults) -> None:
        _ = results
        self.calls.append('on_train_policy_end')

    def on_val_policy_end(self, results: core.ValStepResults) -> None:
        _ = results
        self.calls.append('on_val_policy_end')

    def on_session_end(self, status: str | None = None) -> None:
        self.calls.append(('on_session_end', status))


# ----- `CallbackDispatcher` tests
def test_dispatcher_register_and_deregister():
    '''
    Given: Empty `CallbackDispatcher` and a `MockCallback`.
    When: Registering and deregistering callback.
    Then: Callback list reflects registration status.
    '''
    dispatcher = disp_mod.CallbackDispatcher()
    mock_cb = MockCallback()

    dispatcher.register(mock_cb)
    assert mock_cb in dispatcher.callbacks

    # duplicate register is ignored
    dispatcher.register(mock_cb)
    assert len(dispatcher.callbacks) == 1

    dispatcher.deregister(mock_cb)
    assert mock_cb not in dispatcher.callbacks


def test_dispatcher_event_broadcasting():
    '''
    Given: `CallbackDispatcher` with registered `MockCallback`.
    When: Broadcasting lifecycle events (such as `on_batch_begin`).
    Then: All registered callbacks receive event notifications.
    '''
    mock_cb = MockCallback()
    dispatcher = disp_mod.CallbackDispatcher([mock_cb])

    dispatcher.on_session_step_begin()
    dispatcher.on_epoch_begin(1)
    dispatcher.on_train_policy_begin()
    dispatcher.on_val_policy_begin()
    dispatcher.on_infer_policy_begin()
    dispatcher.on_batch_begin('Training', 1)
    dispatcher.on_val_batch_end()
    dispatcher.on_infer_batch_end()
    dispatcher.on_epoch_end(1)
    dispatcher.on_train_policy_end(core.TrainStepResults())
    dispatcher.on_val_policy_end(core.ValStepResults())
    dispatcher.on_session_end(status='COMPLETED')

    assert mock_cb.calls == [
        'on_session_step_begin',
        'on_epoch_begin',
        'on_train_policy_begin',
        'on_val_policy_begin',
        'on_infer_policy_begin',
        'on_batch_begin',
        'on_val_batch_end',
        'on_infer_batch_end',
        'on_epoch_end',
        'on_train_policy_end',
        'on_val_policy_end',
        ('on_session_end', 'COMPLETED'),
    ]


def test_dispatcher_tracker_run_id_reads_first_non_none():
    '''
    Given: Dispatcher with a callback exposing `tracker_run_id`.
    When: Accessing `tracker_run_id` and ending session with `PRUNED`.
    Then: Return the exposed run ID and propagate status to callbacks.
    '''
    class _TrackedStub(MockCallback):
        tracker_run_id = 'mlflow-run-42'

    stub = _TrackedStub()
    dispatcher = disp_mod.CallbackDispatcher([MockCallback(), stub])
    assert dispatcher.tracker_run_id == 'mlflow-run-42'

    dispatcher.on_session_end(status='PRUNED')
    assert ('on_session_end', 'PRUNED') in stub.calls


# ----- `build_dispatcher` factory tests
def test_build_dispatcher_default():
    '''
    Given: No trackers specified for `build_dispatcher`.
    When: Building dispatcher.
    Then: Dispatcher is created with logging and tracking callbacks.
    '''
    dispatcher = builder_mod.build_dispatcher()

    assert isinstance(dispatcher, disp_mod.CallbackDispatcher)
    assert len(dispatcher.callbacks) == 4


def test_build_dispatcher_tensorboard_missing_uri():
    '''
    Given: 'tb' in trackers without URI.
    When: Building dispatcher.
    Then: Raise `AssertionError` for missing URI.
    '''
    with pytest.raises(AssertionError, match='URI not provided'):
        builder_mod.build_dispatcher(trackers=['tb'], uri=None)
