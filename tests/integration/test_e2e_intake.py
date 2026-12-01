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

'''Integration tests for continuous end-to-end data intake workflow.'''

# standard imports
import pathlib
# local imports
import landseg.artifacts as artifacts
import landseg.execution as execution


# ----- `e2e-intake` workflow integration tests
def test_e2e_intake_workflow_success(
    tmp_path: pathlib.Path,
    etl_config_factory,
):
    '''
    Given: Canonical raw raster inputs on the filesystem.
    When: Running `e2e-intake` workflow via `execution.execute_command`.
    Then: Harmonize rasters and ingest into canonical block pool.
    '''
    config = etl_config_factory(tmp_path, rebuild_ingest=False)
    config.data.ingestion.harmonization_run = None

    config.command = 'world-grid'
    execution.execute_command(config)

    config.command = 'e2e-intake'
    execution.execute_command(config)

    h_run = tmp_path / 'harmonized' / 'run_0001'
    assert (h_run / 'report.json').exists()
    assert (h_run / 'valid_pixel_mask.vrt').exists()

    i_root = tmp_path / 'ingested_data'
    assert (i_root / 'run_0001' / 'report.json').exists()
    assert (i_root / 'data_blocks' / 'catalog.json').exists()
    assert (i_root / 'data_blocks' / 'schema.json').exists()
    catalog_fpath = i_root / 'data_blocks' / 'catalog.json'
    catalog = artifacts.Controller[dict](catalog_fpath).fetch()
    assert catalog
    assert len(catalog) > 0
