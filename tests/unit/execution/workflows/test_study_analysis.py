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

'''Unit tests for study analysis workflow.'''

# standard imports
import typing
# third-party imports
import omegaconf
import optuna
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.workflows.study_analysis as analysis_pipeline
import landseg.study as study


# ----- `execute_study_analysis` workflow tests
def test_analyze_pipeline_persists_canonical_sweep_summary_and_honors_direction(
    tmp_path,
):
    '''
    Given: A `minimize` Optuna study persisted in SQLite storage.
    When: `execute_study_analysis` is called.
    Then: Rank lowest value first, write `SweepSummary` exclusively
        under `ArtifactPaths.sweeps`, and create no legacy `analysis/`
        folder (AC-1, AC-6).
    '''
    exp_root = tmp_path / 'exp'
    db_fp = tmp_path / 'analysis_test.db'
    storage_uri = f'sqlite:///{db_fp.as_posix()}'

    opt_study = optuna.create_study(
        study_name='min_analysis',
        storage=storage_uri,
        direction='minimize',
    )
    opt_study.optimize(lambda t: [0.55, 0.14, 0.32][t.number], n_trials=3)

    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.command = 'study-analysis'
    schema.execution.exp_root = str(exp_root)
    schema.study.sweep.study_name = 'min_analysis'
    schema.study.sweep.storage = storage_uri
    schema.study.sweep.direction = 'minimize'
    config = typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )

    result = analysis_pipeline.execute_study_analysis(config)
    assert result['schema_id'] == 'sweep_summary/v0.1.0'
    assert result['direction'] == 'minimize'
    assert result['best_trial']['value'] == pytest.approx(0.14)
    assert [r['value'] for r in result['ranked_trials']] == [0.14, 0.32, 0.55]

    assert not (exp_root / 'analysis').exists()
    loaded = study.load_sweep_summary(
        artifacts.ArtifactPaths.from_exp_root(exp_root).sweeps,
        'min_analysis',
    )
    assert loaded.as_dict == result
