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
Session construction and wiring utilities.

Assembles all components required to execute a multi-head model
workflow, including data loading, runtime execution, task components,
instrumentation, and orchestration runners.

This module defines factory entry points for building session variants
(e.g., overfit, evaluation, continuous training, curriculum training)
from shared configuration and runtime context.

Configuration is split into:
    - `config` (static): Defines what to build (components, runtime
      behavior, scheduling).
    - `context` (dynamic): Defines how the session is executed (device,
      logging, paths).

This separation enables reuse of configuration across execution modes
while keeping invocation-specific concerns explicit.

Public APIs:
    - `SessionBuildContext`: Runtime context for session construction.
    - `SessionConfigShape`: Protocol for session assembly config.
    - `build_session_runner`: Build a configured session runner.
'''

# standard imports
import dataclasses
import pathlib
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.session.logger as session_logger
import landseg.session.data as data
import landseg.session.engine as engine_mod
import landseg.session.instrumentation as instrumentation
import landseg.session.orchestration as orchestration_mod


# ----- typing alises
SessionType = typing.Literal[
    'overfit',
    'evaluate',
    'continuous',
    'curriculum',
]


# ----- public types
# pylint: disable=missing-function-docstring
class SessionConfigShape(typing.Protocol):
    '''Interface for session construction configuration.'''
    @property
    def dataloader(self) -> data.DataLoaderConfig: ...
    @property
    def engine(self) -> engine_mod.EngineConfigShape: ...
    @property
    def orchestration(self) -> orchestration_mod.OrchestrationConfigShape: ...
# pylint: enable=missing-function-docstring


# ----- public dataclasses
@dataclasses.dataclass
class SessionBuildContext:
    '''Context for session construction.'''
    device: str
    session_paths: artifacts.SessionPaths
    eval_dataset: typing.Literal['val', 'test'] = 'val'
    logger: session_logger.SessionLogger | None = None
    trackers: list[typing.Literal['tb', 'mlflow']] | None = None
    tracking_uri: str | pathlib.Path | None = None
    is_databricks: bool = False
    seed: int | None = None
    deterministic: bool = False
    run_record_identity: dict[str, typing.Any] | None = None


# ----- public functions
@typing.overload
def build_session_runner(
    *,
    dataspecs: core.DataSpecs,
    model: core.MultiheadModelLike,
    config: SessionConfigShape,
    context: SessionBuildContext,
    session_type: typing.Literal['overfit', 'evaluate'],
) -> engine_mod.EpochRunner: ...


@typing.overload
def build_session_runner(
    *,
    dataspecs: core.DataSpecs,
    model: core.MultiheadModelLike,
    config: SessionConfigShape,
    context: SessionBuildContext,
    session_type: typing.Literal['continuous'],
) -> orchestration_mod.ContinuousRunner: ...


@typing.overload
def build_session_runner(
    *,
    dataspecs: core.DataSpecs,
    model: core.MultiheadModelLike,
    config: SessionConfigShape,
    context: SessionBuildContext,
    session_type: typing.Literal['curriculum'],
) -> orchestration_mod.CurriculumRunner: ...


def build_session_runner(
    *,
    dataspecs: core.DataSpecs,
    model: core.MultiheadModelLike,
    config: SessionConfigShape,
    context: SessionBuildContext,
    session_type: SessionType,
) -> (
    engine_mod.EpochRunner |
    orchestration_mod.ContinuousRunner |
    orchestration_mod.CurriculumRunner
):
    '''
    Build a configured session runner for the requested workflow type.

    Args:
        dataspecs:
            Dataset specifications providing splits, head counts, and
            label color map metadata.
        model:
            Multi-head segmentation model instance.
        config:
            Session configuration supplying dataloader, engine, and
            orchestration settings.
        context:
            Runtime build context containing device, paths, logger,
            and experiment tracker configuration.
        session_type:
            Target session mode (`'overfit'`, `'evaluate'`,
            `'continuous'`, or `'curriculum'`).

    Returns:
        engine_mod.EpochRunner | orchestration_mod.ContinuousRunner | orchestration_mod.CurriculumRunner:
            Configured epoch or orchestration runner matching
            `session_type`.
    '''
    logger = context.logger

    if session_type in ['overfit', 'evaluate']:
        dispatcher = instrumentation.build_dispatcher(logger=logger)
        return engine_mod.build_engine(
            _get_engine_context(
                dataspecs,
                model,
                dispatcher,
                config,
                logger=logger,
                seed=context.seed,
            ),
            config.engine,
            mode='eval_only' if session_type == 'evaluate' else 'train_eval',
            eval_dataset=context.eval_dataset,
            device=context.device,
        )

    if context.trackers is not None:
        _trackers = context.trackers
        tracking_uri = context.tracking_uri
    elif context.is_databricks:
        _trackers = ['mlflow']
        tracking_uri = context.tracking_uri or 'databricks'
    else:
        _trackers = ['tb']
        tracking_uri = context.tracking_uri or context.session_paths.logs

    if 'tb' in _trackers and tracking_uri is None:
        tracking_uri = context.session_paths.logs

    dispatcher = instrumentation.build_dispatcher(
        trackers=typing.cast(list[typing.Literal['tb', 'mlflow']], _trackers),
        uri=tracking_uri,
        label_color_map=dataspecs.meta.label_color_map,
        logger=logger,
    )
    epoch_engine = engine_mod.build_engine(
        _get_engine_context(
            dataspecs,
            model,
            dispatcher,
            config,
            logger=logger,
            seed=context.seed,
        ),
        config.engine,
        mode='train_eval',
        eval_dataset=context.eval_dataset,
        device=context.device,
    )

    if session_type == 'continuous':
        return orchestration_mod.build_runner(
            epoch_engine,
            config.orchestration,
            dispatcher,
            context.session_paths,
            runner_type='continuous',
            run_record_identity=context.run_record_identity,
        )

    return orchestration_mod.build_runner(
        epoch_engine,
        config.orchestration,
        dispatcher,
        context.session_paths,
        runner_type='curriculum',
        run_record_identity=context.run_record_identity,
    )


# ----- private helpers
def _get_engine_context(
    dataspecs: core.DataSpecs,
    model: core.MultiheadModelLike,
    dispatcher: instrumentation.CallbackDispatcher,
    config: SessionConfigShape,
    *,
    logger: session_logger.SessionLogger | None = None,
    seed: int | None = None,
) -> engine_mod.EngineContext:
    '''Simple helper to return `EngineContext`.'''
    dataloaders = data.build_dataloaders(
        dataspecs,
        config.dataloader,
        seed=seed,
        logger=logger,
    )
    return engine_mod.EngineContext(
        dataspecs=dataspecs,
        model=model,
        dataloaders=dataloaders,
        dispatcher=dispatcher,
    )
