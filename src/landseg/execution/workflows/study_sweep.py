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
Study sweep execution entrypoints.

Bridges project training pipelines with `landseg.study.run_sweep` and
persists canonical `SweepSummary` (`sweep_summary/v0.1.0`) envelopes via
`ArtifactPaths.sweeps`.

Public APIs:
    - `execute_study_sweep`: Run Optuna sweep and persist summary.
'''

# standard imports
import pathlib
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.execution.pipelines as pipelines
import landseg.study as study


# ----- typing aliases
StepGenerator = typing.Generator[core.SessionStepSummary, None, None]
StepRunner: typing.TypeAlias = typing.Callable[..., StepGenerator]


# ----- public functions
def execute_study_sweep(config: configs.RootConfig) -> dict[str, typing.Any]:
    '''
    Execute a configured study sweep and persist `SweepSummary`.

    Args:
        config:
            Root execution configuration containing study settings.

    Returns:
        dict[str, typing.Any]:
            Mapping with `'best_value'`, `'best_params'`, and persisted
            summary metadata when available.
    '''
    opt_study = study.run_sweep(_build_runner, config)
    best_value, best_params = _extract_best_result(opt_study)
    result: dict[str, typing.Any] = {
        'best_value': best_value,
        'best_params': best_params,
    }

    sweep_paths = _resolve_sweep_paths(config)
    if hasattr(opt_study, 'trials') and sweep_paths is not None:
        summary = study.build_sweep_summary(
            opt_study,
            config,
            sweeps_root=sweep_paths.root,
        )
        written = study.persist_sweep_artifacts(
            summary,
            opt_study,
            sweep_paths,
        )
        result['study_name'] = summary.study_name
        result['best_trial_number'] = (
            summary.best_trial['trial_number']
            if summary.best_trial is not None
            else None
        )
        result['sweep_summary_fpath'] = (
            str(written['summary']) if written['summary'] is not None else None
        )
        result['baseline_anchor'] = summary.baseline_anchor

    return result


# ----- private helpers
def _extract_best_result(
    opt_study: typing.Any,
) -> tuple[float | None, dict[str, typing.Any]]:
    '''Safely extract `(best_value, best_params)` when trials exist.'''
    try:
        return opt_study.best_value, dict(opt_study.best_params)
    except ValueError:
        return None, {}


def _resolve_sweep_paths(
    config: configs.RootConfig,
) -> artifacts.SweepPaths | None:
    '''Resolve `SweepPaths` from config or session output directory.'''
    art = artifacts.ArtifactPaths.from_config(config)
    try:
        return art.sweeps
    except ValueError:
        if art.session_root is not None:
            return artifacts.SweepPaths.from_artifacts_dir(art.session_root)
        return None


def _build_runner(cfg: configs.RootConfig) -> tuple[pathlib.Path, StepRunner]:
    '''Build a continuous training session runner.'''
    cfg.session.mode = 'continuous'
    cfg.session.orchestration.monitor.metric_name = (
        cfg.study.sweep.selection_metric
    )
    cfg.session.orchestration.monitor.track_mode = (
        'min' if cfg.study.sweep.direction == 'minimize' else 'max'
    )

    artifact_paths = artifacts.ArtifactPaths.from_config(cfg)
    session_paths = artifacts.SessionPaths.allocate_run(
        artifact_paths.session.root
    )
    session_paths.init_pipeline_folders()

    def run_wrapper():
        training_pipeline = pipelines.ModelTraining(
            cfg,
            artifact_paths=artifact_paths,
            pipeline_paths=session_paths,
            disable_console_logging=True,
        )
        training_pipeline.prepare_run()

        runner = training_pipeline.build_session_runner(
            mode_override='continuous'
        )
        logger = training_pipeline.logger
        assert logger is not None

        status = 'FAILED'
        try:
            yield from runner.run()
            status = 'COMPLETED'

        except GeneratorExit:
            status = 'PRUNED'
            raise

        except KeyboardInterrupt:
            status = 'INTERRUPTED'
            logger.warning('Trial execution interrupted by user')
            raise

        except Exception as err:
            status = 'FAILED'
            logger.error(f'Trial execution failed: {err}', exc_info=True)
            raise

        finally:
            logger.set_status(status)
            logger.log_sep()
            logger.close()

    return session_paths.step_results, run_wrapper
