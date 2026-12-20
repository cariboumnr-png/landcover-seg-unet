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

'''Integration tests for the single-block `diagnose-overfit` workflow.'''

# standard imports
import json
import pathlib
# third-party imports
import pytest
# local imports
import landseg.execution as execution


# ----- `diagnose-overfit` workflow integration tests
def test_diagnose_overfit_end_to_end_and_block_reuse(
    tmp_path: pathlib.Path,
    etl_config_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    '''
    Given: Harmonized synthetic rasters and a `diagnose-overfit` config.
    When: Running `diagnose-overfit` twice on CPU with bounded epochs.
    Then: Build and cache a real diagnostic block, execute overfit
        training epochs, and persist valid `overfit_summary.json`.
    '''
    cfg = etl_config_factory(tmp_path)
    cfg.data.world_grid.tile_size = (128, 128)
    cfg.data.world_grid.tile_stride = (128, 128)
    cfg.models.model_body_registry['unet'].base_ch = 4
    cfg.session.device = 'cpu'
    cfg.session.seed = 42
    cfg.session.dataloader.patch_size = 16
    cfg.session.dataloader.batch_size = 2
    cfg.session.engine.engine_exec.use_amp = False

    cfg.command = 'world-grid'
    execution.execute_command(cfg)
    cfg.command = 'data-harmonize'
    execution.execute_command(cfg)

    monkeypatch.setattr('landseg._constants.OVERFIT_MAX_EPOCH', 2)
    cfg.command = 'diagnose-overfit'
    execution.execute_command(cfg)

    overfit_dir = tmp_path / 'exp' / 'sessions' / 'overfit_test'
    summary_fp = overfit_dir / 'log' / 'overfit_summary.json'
    assert summary_fp.is_file()
    summary = json.loads(summary_fp.read_text(encoding='utf-8'))
    assert summary['pipeline'] == 'diagnose_overfit'
    assert summary['status'] in {'SUCCESS', 'FAILED'}
    assert summary['results']['final_epoch'] >= 1
    cached_blocks = list(overfit_dir.glob('*.npz'))
    assert len(cached_blocks) == 1

    execution.execute_command(cfg)
    assert list(overfit_dir.glob('*.npz')) == cached_blocks
