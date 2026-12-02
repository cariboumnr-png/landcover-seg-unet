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

'''Integration tests verifying seeded CPU training reproducibility.'''

# standard imports
import pathlib
import typing
# third-party imports
import omegaconf
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution as execution


# ----- cpu training reproducibility integration tests
def test_seeded_cpu_training_reproducibility(
    tmp_path: pathlib.Path,
    prepared_dummy_dataset,
):
    '''
    Given: Prepared dummy raster dataset and deterministic CPU training
        configs.
    When: Running `model-train` with seed `101` twice and seed `202` once.
    Then: Matching seeds produce identical `step_results.json` metrics
        while different seeds diverge (ADR-0071 AC-2).
    '''
    prep_root = prepared_dummy_dataset(tmp_path)

    try:
        steps_a = _run_seeded_training(
            prep_root=prep_root,
            exp_root=tmp_path / 'exp_a',
            seed=101,
        )
        steps_b = _run_seeded_training(
            prep_root=prep_root,
            exp_root=tmp_path / 'exp_b',
            seed=101,
        )
        steps_c = _run_seeded_training(
            prep_root=prep_root,
            exp_root=tmp_path / 'exp_c',
            seed=202,
        )
    finally:
        torch.use_deterministic_algorithms(False)

    assert len(steps_a) == len(steps_b) == len(steps_c) == 2
    assert steps_a == steps_b
    assert steps_a != steps_c


# ----- private helpers
def _run_seeded_training(
    *,
    prep_root: pathlib.Path,
    exp_root: pathlib.Path,
    seed: int,
) -> list[dict[str, typing.Any]]:
    '''Execute two CPU epochs and return parsed `step_results.json`.'''
    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = str(exp_root)
    schema.execution.verbosity = 'silent'
    schema.data.preparation.output_dpath = str(prep_root)

    schema.models.model_body_registry.unet.base_ch = 4
    schema.session.device = 'cpu'
    schema.session.seed = seed
    schema.session.deterministic = True
    schema.session.dataloader.patch_size = 16
    schema.session.dataloader.batch_size = 2
    schema.session.engine.engine_exec.use_amp = False

    phase_0 = schema.session.orchestration.curriculum.single.phases[0]
    phase_0.num_epochs = 2
    phase_0.start_epoch = 1

    cfg = typing.cast(configs.RootConfig, omegaconf.OmegaConf.to_object(schema))
    cfg.command = 'model-train'
    execution.execute_command(cfg)

    run_paths = artifacts.resolve_session_run(exp_root, run_id='run_0001')
    assert run_paths.run_record.is_file()
    payload = artifacts.Controller[dict[str, typing.Any]](
        run_paths.step_results
    ).fetch()
    assert payload is not None
    assert payload['schema_id'] == 'step_results/v0.1.0'
    assert payload['status'] == 'COMPLETED'
    steps = payload['steps']
    assert isinstance(steps, list)
    return steps
