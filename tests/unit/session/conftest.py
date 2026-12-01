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

'''Fixtures for testing `landseg.session` module.'''

# pylint: disable=redefined-outer-name

# standard imports
import types
# third-party imports
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.session.data as session_data
import landseg.session.engine.batch as session_batch
import landseg.session.engine.epoch as session_epoch
import landseg.session.engine.optim as session_optim
import landseg.session.engine.tasks as session_tasks
import landseg.session.instrumentation as session_inst


@pytest.fixture
def session_config():
    '''Provide a default `SessionConfig` instance.'''
    return configs.SessionConfig()


@pytest.fixture
def mock_session_paths(tmp_path):
    '''Provide `SessionPaths` rooted at a temporary directory.'''
    return artifacts.SessionPaths.allocate_run(tmp_path / 'temp_results')


@pytest.fixture
def mock_dataloaders(dataspecs, session_config):
    '''Build `DataLoaders` from `dataspecs` and `session_config`.'''
    return session_data.build_dataloaders(dataspecs, session_config.dataloader)


@pytest.fixture
def mock_engine_tasks(dataspecs, session_config):
    '''Build default `EngineTasks` from `dataspecs` and `session_config`.'''
    return session_tasks.build_engine_tasks(
        dataspecs,
        session_config.engine_tasks,
    )


@pytest.fixture
def mock_hspecs(mock_engine_tasks):
    '''Return `HeadSpecs` from `mock_engine_tasks`.'''
    return mock_engine_tasks.headspecs


@pytest.fixture
def mock_hlosses(mock_engine_tasks):
    '''Return `HeadLosses` from `mock_engine_tasks`.'''
    return mock_engine_tasks.headlosses


@pytest.fixture
def mock_hmetrics(mock_engine_tasks):
    '''Return `HeadMetrics` from `mock_engine_tasks`.'''
    return mock_engine_tasks.headmetrics


@pytest.fixture
def mock_constraint():
    '''Provide a factory creating multi-task constraint rule stubs.'''
    def _create(
        name: str = 'rule_1',
        source_head: str = 'head_1',
        trigger_val: int = 1,
        target_head: str = 'head_2',
        forbidden: list[int] | None = None,
    ):
        return types.SimpleNamespace(
            name=name,
            source_head=source_head,
            trigger_val=trigger_val,
            target_head=target_head,
            forbidden=[2] if forbidden is None else forbidden,
        )
    return _create


@pytest.fixture
def mock_runtime(dataspecs, mock_dataloaders, mock_model, session_config):
    '''Build `EngineRuntime` with engine, optimizer, and tasks.'''
    batch_engine = session_batch.build_batch_engine(
        dataspecs=dataspecs,
        dataloaders=mock_dataloaders,
        model=mock_model,
        config=session_config.engine_exec,
        device='cpu',
    )
    optimization = session_optim.build_optimization(
        model=mock_model,
        config=session_config.engine_optim,
    )
    engine_tasks = session_tasks.build_engine_tasks(
        dataspecs,
        session_config.engine_tasks,
    )
    return session_epoch.EngineRuntime(
        engine=batch_engine,
        engine_optim=optimization,
        engine_tasks=engine_tasks,
    )


@pytest.fixture
def mock_dispatcher():
    '''Provide an empty `CallbackDispatcher` instance.'''
    return session_inst.CallbackDispatcher([])


@pytest.fixture
def mock_evaluator(mock_runtime, mock_dataloaders, mock_dispatcher):
    '''Build `MultiHeadEvaluator` bound to mock runtime and loaders.'''
    return session_epoch.MultiHeadEvaluator(
        val_every=1,
        infer_every=1,
        dataset='val',
        engine_runtime=mock_runtime,
        dataloaders=mock_dataloaders,
        dispatcher=mock_dispatcher,
        device='cpu',
    )


@pytest.fixture
def mock_trainer(mock_runtime, mock_dataloaders, mock_dispatcher):
    '''Build `MultiHeadTrainer` bound to mock runtime and loaders.'''
    return session_epoch.MultiHeadTrainer(
        update_every=1,
        engine_runtime=mock_runtime,
        dataloaders=mock_dataloaders,
        dispatcher=mock_dispatcher,
        device='cpu',
    )
