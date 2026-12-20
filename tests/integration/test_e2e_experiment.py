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

'''Integration tests for complete end-to-end experiment lifecycle.'''

# standard imports
import pathlib
# local imports
import landseg.artifacts as artifacts
import landseg.execution as execution
import landseg.session as session


# ----- `e2e-experiment` lifecycle integration tests
def test_full_ml_experiment_and_evaluate_lifecycle(
    tmp_path: pathlib.Path,
    etl_config_factory,
):
    '''
    Given: Canonical dummy raw raster datasets and manifest.
    When: `e2e-experiment` runs end-to-end, followed by `model-evaluate`.
    Then: Produce all ETL artifacts, train UNet model, and evaluate
        checkpoint.
    '''
    exp_root = tmp_path / 'exp'
    config = etl_config_factory(tmp_path, exp_root=exp_root)
    config.models.model_body_registry['unet'].base_ch = 4
    config.session.seed = 42
    config.session.dataloader.patch_size = 16
    config.session.dataloader.batch_size = 2
    config.session.engine.engine_exec.use_amp = False

    phase_0 = config.session.orchestration.curriculum.single.phases[0]
    phase_0.num_epochs = 1
    phase_0.start_epoch = 1

    config.command = 'e2e-experiment'
    execution.execute_command(config)

    _assert_etl_artifacts(tmp_path)
    final_ckpt = _assert_train_artifacts(exp_root)

    config.session.evaluation.checkpoint = final_ckpt
    config.session.evaluation.split = 'val'
    config.command = 'model-evaluate'
    execution.execute_command(config)

    eval_report_fpath = exp_root / 'sessions' / 'run_0002' / 'report.json'
    assert eval_report_fpath.exists()
    eval_report = artifacts.Controller[dict](eval_report_fpath).fetch()
    assert eval_report
    assert eval_report['status'] == 'SUCCESS'


# ----- private assertion helpers
def _assert_etl_artifacts(tmp_path: pathlib.Path) -> None:
    '''Assert world-grid, harmonize, ingest, and prepare outputs exist.'''
    world_grid_fpath = (
        tmp_path / 'world_grids' / 'grid_row_256_128_col_256_128.json'
    )
    assert world_grid_fpath.exists()

    harm_run_1 = tmp_path / 'harmonized' / 'run_0001'
    assert (harm_run_1 / 'report.json').exists()
    assert (harm_run_1 / 'valid_pixel_mask.vrt').exists()

    ingest_root = tmp_path / 'ingested_data'
    assert (ingest_root / 'data_blocks' / 'catalog.json').exists()
    assert (ingest_root / 'data_blocks' / 'schema.json').exists()

    prep_root = tmp_path / 'prepared_data'
    assert (prep_root / 'block_splits_source.json').exists()
    assert (prep_root / 'block_splits_prepared.json').exists()
    assert (prep_root / 'image_stats.json').exists()


def _assert_train_artifacts(exp_root: pathlib.Path) -> pathlib.Path:
    '''Assert completed training artifacts exist and return final ckpt.'''
    train_report_fpath = exp_root / 'sessions' / 'run_0001' / 'report.json'
    assert train_report_fpath.exists()
    train_report = artifacts.Controller[dict](train_report_fpath).fetch()
    assert train_report
    assert train_report['status'] == 'COMPLETED'

    ckpt_dir = exp_root / 'sessions' / 'run_0001' / 'checkpoints'
    assert ckpt_dir.exists()
    assert len(list(ckpt_dir.glob('*.pt'))) >= 1

    train_run = artifacts.resolve_session_run(exp_root, run_id='run_0001')
    assert train_run.checkpoint_catalog.is_file()
    assert train_run.training_curves.is_file()
    assert train_run.run_record.is_file()
    train_record = artifacts.Controller[dict](train_run.run_record).fetch()
    assert train_record['schema_id'] == 'run_record/v0.1.0'
    assert train_record['status'] == 'COMPLETED'
    assert train_record['final_checkpoint'] is not None
    final_ckpt = session.CheckpointCatalog.from_run(train_run).final
    assert final_ckpt.is_file()
    return final_ckpt
