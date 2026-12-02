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

'''Shared lazy fixtures for `tests/unit/` suites.'''

# third-party imports
import pytest


# ----- private fixtures
@pytest.fixture(scope='session')
def _shared_block_files(tmp_path_factory: pytest.TempPathFactory):
    '''Build shared 256x256 legacy test blocks once per session.'''
    # pylint: disable=import-outside-toplevel
    import tests.fixtures.data as data_fixtures

    block_dir = tmp_path_factory.mktemp('dataspecs_blocks')
    specs = data_fixtures.make_disk_dataspecs(block_dir, height_width=256)
    return {
        'train_block': specs.splits.train['train_block'],
        'val_block': specs.splits.val['val_block'],
        'test_block': specs.splits.test['test_block'],
    }


@pytest.fixture(scope='session')
def _shared_micro_block_dir(tmp_path_factory: pytest.TempPathFactory):
    '''Build shared 32x32 micro test blocks once per session.'''
    return tmp_path_factory.mktemp('micro_dataspecs_blocks')


# ----- public fixtures
@pytest.fixture
def in_memory_dataspecs():
    '''Provide in-memory `DataSpecs` without physical disk blocks.'''
    # pylint: disable=import-outside-toplevel
    import tests.fixtures.data as data_fixtures

    return data_fixtures.make_in_memory_dataspecs(height_width=256)


@pytest.fixture
def micro_dataspecs():
    '''Provide fast 32x32 in-memory `DataSpecs` for unit tests.'''
    # pylint: disable=import-outside-toplevel
    import tests.fixtures.data as data_fixtures

    return data_fixtures.make_in_memory_dataspecs(height_width=32)


@pytest.fixture
def dataspecs(_shared_block_files):
    '''Provide fresh `DataSpecs` backed by session data blocks.'''
    # pylint: disable=import-outside-toplevel,redefined-outer-name
    import tests.fixtures.data as data_fixtures

    specs = data_fixtures.make_in_memory_dataspecs(height_width=256)
    specs.splits.train['train_block'] = _shared_block_files['train_block']
    specs.splits.val['val_block'] = _shared_block_files['val_block']
    specs.splits.test['test_block'] = _shared_block_files['test_block']
    return specs


@pytest.fixture
def micro_disk_dataspecs(_shared_micro_block_dir):
    '''Provide fast 32x32 disk-backed `DataSpecs` for unit tests.'''
    # pylint: disable=import-outside-toplevel,redefined-outer-name
    import tests.fixtures.data as data_fixtures

    return data_fixtures.make_disk_dataspecs(
        _shared_micro_block_dir,
        height_width=32,
    )


@pytest.fixture
def mock_model():
    '''Provide a lightweight `MultiheadModelLike` stub for unit tests.'''
    # pylint: disable=import-outside-toplevel
    import tests.fixtures.models as model_fixtures

    return model_fixtures.make_fake_multihead_model()


@pytest.fixture
def runtime_env_stubber(monkeypatch: pytest.MonkeyPatch):
    '''Return helper patching device, git, and host helpers on `runtime`.'''
    # pylint: disable=import-outside-toplevel
    import landseg.runtime as runtime

    def _install(git_state: dict[str, bool] | None = None) -> None:
        monkeypatch.setattr(runtime, 'resolve_device', lambda _dev: 'cpu')
        monkeypatch.setattr(runtime, 'get_device_name', lambda _dev: 'CPU')
        monkeypatch.setattr(runtime, 'is_databricks', lambda: False)
        monkeypatch.setattr(
            runtime,
            'collect_environment_info',
            lambda **_k: {'device': 'cpu'},
        )
        monkeypatch.setattr(runtime, 'get_git_commit', lambda: 'deadbeef')
        monkeypatch.setattr(
            runtime,
            'is_git_dirty',
            lambda: False if git_state is None else git_state['dirty'],
        )
    return _install


@pytest.fixture
def dummy_checkpoint_recorder():
    '''Return helper persisting dummy checkpoints and recording catalog.'''
    # pylint: disable=import-outside-toplevel
    import pathlib
    import typing
    import torch
    import landseg.artifacts as artifacts
    import landseg.session as session
    import tests.fixtures.models as model_fixtures

    def _record(sp: artifacts.SessionPaths, val: float) -> pathlib.Path:
        best_ck = sp.best_checkpoint('base')
        last_ck = sp.last_checkpoint('base')
        model = typing.cast(
            typing.Any,
            model_fixtures.make_fake_multihead_model(),
        )
        meta: artifacts.CheckpointMeta = {'metric': val, 'epoch': 1, 'step': 1}
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for fp in (best_ck, last_ck):
            artifacts.save_checkpoint(
                model=model,
                fpath=fp,
                ckpt_meta=meta,
                optimizer=opt,
                scheduler=None,
            )
        cat = session.CheckpointCatalog(run=sp)
        cat.record_save(
            'base',
            last_fpath=last_ck,
            epoch=1,
            best_fpath=best_ck,
            metric=val,
        )
        cat.mark_phase_completed('base')
        cat.persist()
        return best_ck
    return _record
