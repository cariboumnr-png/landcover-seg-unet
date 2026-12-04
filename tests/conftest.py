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

'''Shared hooks and lightweight fixtures for the landseg test suite.'''

# standard imports
import pathlib
# third-party imports
import pytest

_TESTS_ROOT = pathlib.Path(__file__).resolve().parent
_ARCH_TEST_FILES = frozenset({
    'test_architecture_guards.py',
})


# ----- pytest hooks
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    '''Apply layer markers automatically based on test file location.'''
    for item in items:
        fpath = item.path
        try:
            rel_parts = fpath.resolve().relative_to(_TESTS_ROOT).parts
        except ValueError:
            continue
        if not rel_parts:
            continue
        if rel_parts[0] == 'integration':
            item.add_marker(pytest.mark.integration)
        elif rel_parts[0] == 'unit':
            if (
                fpath.name in _ARCH_TEST_FILES
                and item.get_closest_marker('slow') is None
            ):
                item.add_marker(pytest.mark.architecture)
            item.add_marker(pytest.mark.unit)


# ----- shared fixtures
@pytest.fixture
def tmp_artifact_root(tmp_path: pathlib.Path) -> pathlib.Path:
    '''Return an isolated temporary experiment root directory.'''
    return tmp_path / 'exp'


@pytest.fixture
def deterministic_seed() -> int:
    '''Seed Python, NumPy, and PyTorch RNGs deterministically.'''
    # pylint: disable=import-outside-toplevel
    import landseg.runtime as runtime

    seed = 42
    runtime.seed_everything(seed)
    return seed


@pytest.fixture(scope='session')
def dummy_data_paths(tmp_path_factory: pytest.TempPathFactory):
    '''Provide isolated session-scoped synthetic pre-harmonization data.'''
    # pylint: disable=import-outside-toplevel
    import tests.fixtures.rasters as raster_fixtures

    return raster_fixtures.ensure_session_dummy_data(tmp_path_factory)


@pytest.fixture
def dummy_geotiff_factory(tmp_path: pathlib.Path):
    '''Return a factory creating temporary tiny GeoTIFF files.'''
    # pylint: disable=import-outside-toplevel
    import tests.fixtures.rasters as raster_fixtures

    return raster_fixtures.make_geotiff_factory(tmp_path)
