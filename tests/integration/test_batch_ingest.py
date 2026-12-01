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

'''Integration tests for batch ingestion workflow.'''

# standard imports
import copy
import pathlib
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution as execution


def _run_cmd(config: configs.RootConfig, cmd: str) -> None:
    '''Dispatch `cmd` via `execution.execute_command`.'''
    config.command = cmd
    execution.execute_command(config)


# ----- batch ingestion workflow tests
def test_batch_ingest_multi_batch_catchup_and_idempotence(
    tmp_path: pathlib.Path,
    etl_config_factory,
):
    '''
    Given: Two completed harmonization runs and no prior ingestion.
    When: `data-ingest` runs in auto pending mode, then runs again.
    Then: Both batches are ingested sequentially, and re-run is a no-op.
    '''
    config = etl_config_factory(tmp_path, rebuild_ingest=False)
    config.data.ingestion.harmonization_run = None

    _run_cmd(config, 'world-grid')
    _run_cmd(config, 'data-harmonize')

    config_batch2 = copy.deepcopy(config)
    config_batch2.data.harmonization.resampling_continuous = 'nearest'
    _run_cmd(config_batch2, 'data-harmonize')

    _run_cmd(config, 'data-ingest')
    out_dpath = pathlib.Path(config.data.ingestion.output_dpath)
    assert (out_dpath / 'run_0001' / 'report.json').exists()
    assert (out_dpath / 'run_0002' / 'report.json').exists()
    assert (out_dpath / 'run_0002' / 'collisions.json').exists()
    assert not (out_dpath / 'run_0003').exists()

    _run_cmd(config, 'data-ingest')
    assert not (out_dpath / 'run_0003').exists()


def test_data_ingest_targeted_harmonization_run(
    tmp_path: pathlib.Path,
    etl_config_factory,
):
    '''
    Given: Multiple harmonization run directories.
    When: `data.ingestion.harmonization_run` is set to 1.
    Then: Ingestion targets `run_0001` output artifacts cleanly.
    '''
    config = etl_config_factory(tmp_path, rebuild_ingest=True)
    config.data.ingestion.harmonization_run = 1

    _run_cmd(config, 'world-grid')
    _run_cmd(config, 'data-harmonize')

    config_batch2 = copy.deepcopy(config)
    config_batch2.data.harmonization.resampling_continuous = 'nearest'
    _run_cmd(config_batch2, 'data-harmonize')

    h_root = tmp_path / 'harmonized'
    assert (h_root / 'run_0001').exists()
    assert (h_root / 'run_0002').exists()

    _run_cmd(config, 'data-ingest')
    out_dpath = pathlib.Path(config.data.ingestion.output_dpath)
    assert (out_dpath / 'data_blocks' / 'catalog.json').exists()
    assert (out_dpath / 'run_0001' / 'report.json').exists()
    assert not (out_dpath / 'run_0002').exists()


def test_data_ingest_with_spectral_and_topo_derivation(
    tmp_path: pathlib.Path,
    etl_config_factory,
):
    '''
    Given: Pipeline config with add_topo and add_spectral configured.
    When: Executing `data-ingest` pipeline via `execution.execute_command`.
    Then: Materialize data blocks with derived feature channels.
    '''
    config = etl_config_factory(tmp_path, rebuild_ingest=True)
    config.data.ingestion.datablocks.add_topo = ['slope']
    config.data.ingestion.datablocks.add_spectral = ['ndvi']

    _run_cmd(config, 'world-grid')
    _run_cmd(config, 'data-harmonize')
    _run_cmd(config, 'data-ingest')

    out_dpath = pathlib.Path(config.data.ingestion.output_dpath)
    assert (out_dpath / 'data_blocks' / 'catalog.json').exists()
    assert (out_dpath / 'data_blocks' / 'schema.json').exists()
    schema = artifacts.Controller[dict](
        out_dpath / 'data_blocks' / 'schema.json'
    ).fetch()
    assert schema


def test_data_harmonize_collision_skip(
    tmp_path: pathlib.Path,
    etl_config_factory,
):
    '''
    Given: An already completed harmonization run.
    When: `data-harmonize` executes again with identical inputs.
    Then: Second run is detected as collision and recorded as SKIPPED.
    '''
    config = etl_config_factory(tmp_path)

    _run_cmd(config, 'world-grid')
    _run_cmd(config, 'data-harmonize')
    _run_cmd(config, 'data-harmonize')

    manifest_fp = (
        pathlib.Path(tmp_path / 'harmonized') / 'harmonization_runs.json'
    )
    runs = artifacts.Controller[dict](manifest_fp).fetch()
    assert runs and len(runs) == 2
    uids = list(runs.keys())
    assert runs[uids[0]]['status'] == 'SUCCESS'
    assert runs[uids[1]]['status'] == 'SKIPPED'
