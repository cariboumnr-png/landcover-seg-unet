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

'''
Optuna study execution utilities.

Creates or resumes an Optuna study with optional baseline anchor
hydration and lineage verification, executes a bounded number of trials,
and returns the executed `optuna.Study` instance.
'''

# standard imports
import typing
# third-party imports
import optuna
# local imports
import landseg.configs as configs
import landseg.study.sweep as sweep
import landseg.study.sweep.anchor as sweep_anchor


# ----- public functions
def run_sweep(
    runner_builder: typing.Callable,
    root_config: configs.RootConfig,
) -> optuna.Study:
    '''
    Create and run an Optuna study using the configured sweep policy.

    Resolves any configured `baseline_entry_id` anchor (hydrating
    controlled model/engine sections when `inherit_baseline=True` and
    verifying `data_identity` and `selection_metric` parity), creates or
    resumes the Optuna `Study`, and executes `n_trials`.

    Args:
        runner_builder:
            Callable accepting a `RootConfig` and returning a tuple of
            step-results output path and step generator runner.
        root_config:
            Root configuration providing sweep settings and base state.

    Returns:
        optuna.Study:
            Executed Optuna study instance containing trial history.
    '''
    resolved_cfg, anchor = sweep_anchor.resolve_sweep_anchor(root_config)
    config = resolved_cfg.study.sweep

    storage = config.storage if config.storage is not None else None
    sampler = optuna.samplers.TPESampler(seed=config.seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=10,
    )

    study = optuna.create_study(
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        study_name=config.study_name,
        direction=config.direction,
        load_if_exists=True,
    )
    study.set_user_attr('preset_name', config.preset_name)
    study.set_user_attr('selection_metric', config.selection_metric)
    study.set_user_attr('direction', config.direction)
    if anchor is not None:
        study.set_user_attr('baseline_entry_id', anchor.entry_id)
        study.set_user_attr('schedule_matched', anchor.schedule_matched)

    objective = sweep.make_objective(runner_builder, resolved_cfg)
    study.optimize(
        objective,
        n_trials=config.n_trials,
        show_progress_bar=True,
    )
    return study
