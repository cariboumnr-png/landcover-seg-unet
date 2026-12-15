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

'''Integration tests for real filesystem preflight blocking and unblocking.'''

# standard imports
import json
import pathlib
# third-party imports
import pytest
# local imports
import landseg.execution as execution


# ----- preflight blocking/unblocking integration tests
def test_preflight_blocks_until_upstream_artifacts_exist(
    tmp_path: pathlib.Path,
    etl_config_factory,
) -> None:
    '''
    Given: A RootConfig pointing to empty output directories in `tmp_path`.
    When: Inspecting readiness and dispatching downstream commands before
        and after upstream ETL stages complete on disk.
    Then: Downstream stages report BLOCKED and raise until upstream
        artifacts exist, then flip to READY and persist JSON reports.
    '''
    cfg = etl_config_factory(tmp_path)

    harm_blocked = execution.run_preflight(cfg, target='data-harmonize')
    assert isinstance(harm_blocked, execution.PreflightResult)
    assert harm_blocked.status == 'BLOCKED'
    assert not harm_blocked.is_ready

    cfg.command = 'data-harmonize'
    with pytest.raises(RuntimeError, match='Preflight validation failed'):
        execution.execute_command(cfg)

    cfg.execution.preflight_strict_mode = True
    with pytest.raises(RuntimeError, match='Strict preflight validation'):
        execution.run_preflight(cfg, target='data-harmonize')
    cfg.execution.preflight_strict_mode = False

    cfg.command = 'world-grid'
    execution.execute_command(cfg)

    harm_ready = execution.run_preflight(cfg, target='data-harmonize')
    assert isinstance(harm_ready, execution.PreflightResult)
    assert harm_ready.status == 'READY'
    assert harm_ready.is_ready

    ingest_blocked = execution.run_preflight(cfg, target='data-ingest')
    assert isinstance(ingest_blocked, execution.PreflightResult)
    assert ingest_blocked.status == 'BLOCKED'

    cfg.command = 'data-harmonize'
    execution.execute_command(cfg)

    preflight_dir = tmp_path / 'exp' / 'preflight'
    before_final = set(preflight_dir.glob('*.json'))

    ingest_ready = execution.run_preflight(cfg, target='data-ingest')
    assert isinstance(ingest_ready, execution.PreflightResult)
    assert ingest_ready.status == 'READY'

    new_reports = set(preflight_dir.glob('*.json')) - before_final
    assert len(new_reports) == 1
    payload = json.loads(next(iter(new_reports)).read_text(encoding='utf-8'))
    assert payload['target'] == 'data-ingest'
    assert payload['status'] == 'READY'
