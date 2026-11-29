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
Optuna objective construction utilities.

This module defines the minimal contract between Optuna-based sweep
orchestration and the project runtime. It translates a static root
configuration into per-trial variants by applying parameter suggestions
from an Optuna Trial, while preserving the invariant that each trial
evaluates to a single scalar objective.

Richer cross-run analysis, multi-metric reporting, and study-level
aggregation are intentionally out of scope and belong to the study
analysis layer defined in ADR-0026.
'''

# standard imports
import contextlib
import copy
import pathlib
import typing
# third-party imports
import optuna
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.session as session
import landseg.study.sweep.mutator as sweep_mutator
import landseg.study.sweep.presets as presets

# aliases
StepGenerator = typing.Generator[core.SessionStepSummary, None, None]
StepRunner: typing.TypeAlias = typing.Callable[..., StepGenerator]

# -------------------------------Public Function-------------------------------
def make_objective(
    runner_builder: typing.Callable[..., tuple[pathlib.Path, StepRunner]],
    cfg: configs.RootConfig,
) -> typing.Callable[[optuna.Trial], float]:
    '''
    Build an Optuna-compatible objective function from a runner builder.

    Binds a project-specific runner builder to an Optuna `Trial` by
    generating a trial-specific configuration according to the active
    sweep preset. Returns the final selected checkpoint metric from
    `CheckpointCatalog` while preserving per-epoch Optuna pruning.

    Args:
        runner_builder:
            Callable accepting a `RootConfig` and returning a tuple of
            step-results output path and step generator runner.
        cfg:
            Base root configuration deep-copied and mutated per trial.

    Returns:
        typing.Callable[[optuna.Trial], float]:
            Objective callable evaluating a single Optuna trial.
    '''
    # Optuna objective invoked once per trial
    def objective(trial: optuna.Trial) -> float:

        # get trial config depending on the objective preset
        objectives_fn = presets.resolve(cfg.study.sweep.preset_name)
        _cfg = copy.deepcopy(cfg)
        mutator = sweep_mutator.TrialMutator(_cfg)
        objectives_fn(mutator, trial)
        selection_metric = mutator.config.study.sweep.selection_metric
        mutator.config.session.orchestration.monitor.metric_name = (
            selection_metric
        )
        trial.set_user_attr('selection_metric', selection_metric)

        # build the runner with trial config
        step_results_path, run = runner_builder(mutator.config)
        run_folder = step_results_path.parent
        if run_folder.is_dir():
            trial.set_user_attr('run_folder', str(run_folder))

        # tracking step results for envelope persistence
        steps: list[dict] = []

        # step results JSON persistence
        steps_ctrl = artifacts.Controller[dict](step_results_path)

        # drive the runner and persist JSON with truthful terminal status
        stream = run()
        trial_status = 'FAILED'
        caught_exc: BaseException | None = None
        try:
            for step in stream:
                value = step.val_metrics_value
                trial.report(value, step.epoch_in_phase)
                steps.append(step.as_dict)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial_status = 'COMPLETED'

        # persist partial step results before propagating the exception
        except optuna.TrialPruned:
            trial_status = 'PRUNED'
            raise

        except KeyboardInterrupt as exc:
            trial_status = 'INTERRUPTED'
            caught_exc = exc
            raise

        except Exception as exc:
            trial_status = 'FAILED'
            caught_exc = exc
            raise

        finally:
            _finalize_trial_stream(stream, caught_exc)
            steps_ctrl.persist({
                'schema_id': 'step_results/v0.1.0',
                'trial_number': trial.number,
                'params': trial.params,
                'status': trial_status,
                'steps': steps,
            })
            if run_folder.is_dir():
                trial.set_user_attr('run_folder', str(run_folder))

        # return CheckpointCatalog final checkpoint metric (Invariant 3 / AC-4)
        run_handle = artifacts.SessionPaths.from_run_folder(run_folder)
        catalog = session.CheckpointCatalog.from_run(run_handle)
        _ = catalog.final
        final_metric = catalog.final_metric
        if final_metric is None:
            raise artifacts.ArtifactError(
                f'Checkpoint catalog in {run_folder} recorded no finite '
                f'metric for final checkpoint ({selection_metric!r})'
            )
        return float(final_metric)

    return objective


# ----- private helpers
def _finalize_trial_stream(
    stream: StepGenerator,
    caught_exc: BaseException | None,
) -> None:
    '''Propagate outer fault or close suspended trial generator cleanly.'''
    if (
        caught_exc is not None
        and getattr(stream, 'gi_frame', None) is not None
    ):
        throw_fn = getattr(stream, 'throw', None)
        if callable(throw_fn):
            with contextlib.suppress(type(caught_exc)):
                throw_fn(caught_exc)
            return
    close_fn = getattr(stream, 'close', None)
    if callable(close_fn):
        close_fn()
