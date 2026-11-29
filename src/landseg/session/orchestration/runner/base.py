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
Orchestration runner base abstractions.

This module defines the shared execution and coordination interface for
training runners that expose training progress as a stream of
epoch-level steps.

Concrete runner implementations (e.g. continuous or curriculum-based)
are responsible for:
    - Driving epoch execution through policies.
    - Translating internal orchestration events into public
      `SessionStepSummary` records.
    - Arbitrating termination and exposing a consistent generator
      contract to external consumers.

This module deliberately contains no training-phase semantics and no
resume logic; such behavior is defined by concrete subclasses and
higher-level CLI orchestration.

Public APIs:
    - `BaseRunner`: Abstract base class for orchestration runners.
    - `BaseRunnerConfig`: Configuration for runner monitors and paths.
'''

# standard imports
import abc
import contextlib
import dataclasses
import pathlib
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.session.contracts as contracts
import landseg.session.orchestration.catalog as catalog
import landseg.session.orchestration.policy as policy
import landseg.session.orchestration.protocols as protocols
import landseg.session.orchestration.run_record as run_record


# ----- public dataclasses
@dataclasses.dataclass
class BaseRunnerConfig:
    '''
    Configuration shared by all runner implementations.

    Attributes:
        artifacts_paths:
            Provider of run-level filesystem paths for checkpoints and
            metric artifacts.
        metric_name:
            Target metric name monitored for best-epoch selection.
        track_heads:
            Optional mapping of head names to aggregation weights.
        track_mode:
            Optimization direction (`'max'` or `'min'`) for tracking.
        enable_early_stop:
            Whether to halt training when patience is exhausted.
        patience_epochs:
            Maximum epochs without improvement before early stopping.
        delta:
            Minimum improvement threshold required to reset patience.
    '''
    artifacts_paths: artifacts.SessionPaths
    metric_name: str = 'iou'
    track_heads: dict[str, float] | None = None
    track_mode: str = 'max'
    enable_early_stop: bool = False
    patience_epochs: int | None = 5
    delta: float | None = 0.0005
    run_record_identity: dict[str, typing.Any] | None = None


# ----- public classes
class BaseRunner(abc.ABC):
    '''
    Abstract base class for generator-based training runners.

    A `BaseRunner` defines the public execution contract for training:
    it exposes progress as a stream of `SessionStepSummary` records and
    delegates all execution semantics to concrete subclasses.

    Responsibilities:
        - Own the public generator interface for training execution.
        - Arbitrate run termination and guarantee emission invariants.
        - Translate internal execution results into immutable steps.
        - Provide common utilities for logging and checkpoint saving.

    Non-responsibilities:
        - Defining training phases or curricula.
        - Managing resume or load behavior.
        - Encapsulating training policy logic.

    Concrete implementations (e.g. continuous or curriculum runners)
    must implement `run()` and `execute()`, defining how epochs and
    phases are orchestrated while preserving the step-stream contract.

    Termination semantics:
        - Runners are the sole authority for stopping execution.
        - Termination may be requested internally (policies) or
          externally (callers), but is always enacted by the runner.
        - Exactly one terminal `SessionStepSummary` is emitted on exit.
    '''

    def __init__(
        self,
        epoch_runner: protocols.EpochEngineLike,
        base_config: BaseRunnerConfig,
        dispatcher: contracts.SessionObserverLike,
    ):
        '''
        Initialize the base runner.

        Configures execution-wide dependencies and tracking settings
        independent of how epochs or phases are orchestrated.

        Note:
            Execution flow, phase semantics, and resume behavior are not
            defined at this level and must be implemented by subclasses
            or higher-level orchestration.

        Args:
            epoch_runner:
                Engine responsible for executing individual epochs.
            base_config:
                Shared runner configuration for paths and tracking.
            dispatcher:
                Callback dispatcher responsible for broadcasting
                lifecycle events to registered observers.
        '''
        # parse arguments
        self.epoch_runner = epoch_runner
        self.config = base_config
        self.dispatcher = dispatcher
        self.tracking = policy.TrackingConfig(
            metric_name=self.config.metric_name,
            track_heads=self.config.track_heads,
            track_mode=self.config.track_mode,
            enable_early_stop=self.config.enable_early_stop,
            patience_epochs=self.config.patience_epochs,
            delta=self.config.delta,
        )
        # internal tracking attributes
        self._is_phase_end: bool = False
        self._current_epoch: int = -1
        self._current_metrics = core.SessionStepResults()
        self._checkpoint_catalog = catalog.CheckpointCatalog(run=self.paths)
        self._terminal_status: str = 'RUNNING'
        self._run_record: run_record.RunRecord | None = None
        if self.config.run_record_identity is not None:
            self._run_record = run_record.RunRecord.start(
                run=self.paths,
                identity=self.config.run_record_identity,
                selection_metric_name=self.config.metric_name,
                tracker_run_id=getattr(self.dispatcher, 'tracker_run_id', None),
            )

    @property
    def terminal_status(self) -> str:
        '''Return current or final terminal status string.'''
        return self._terminal_status

    @property
    def trainer(self) -> protocols.EngineBaseLike:
        '''Return training policy engine.'''
        assert self.epoch_runner.trainer # typing
        return self.epoch_runner.trainer

    @property
    def evaluator(self) -> protocols.EngineBaseLike:
        '''Return evaluating policy engine.'''
        assert self.epoch_runner.evaluator # typing
        return self.epoch_runner.evaluator

    @property
    def paths(self) -> artifacts.SessionPaths:
        '''Return the run-level artifacts file paths class.'''
        return self.config.artifacts_paths

    @abc.abstractmethod
    def run(self) -> typing.Generator[core.SessionStepSummary, None, None]:
        '''
        Execute training as a stream of `SessionStepSummary` records.

        Implementations must yield one `SessionStepSummary` per
        completed epoch, emit one terminal summary at run termination,
        avoid exposing partial execution state, and preserve generator
        semantics under both normal completion and early stopping.

        Yields:
            core.SessionStepSummary:
                Summary emitted after each completed epoch and run end.
        '''

    def execute(self) -> float:
        '''
        Execute training synchronously and return a scalar result.

        This is a convenience adapter that fully consumes the step
        stream produced by `run()` and derives a terminal scalar value,
        typically used by CLI workflows and legacy integrations.

        Returns:
            float:
                Selected best metric from `CheckpointCatalog`, falling
                back to final epoch target metric when unavailable.

        Raises:
            RuntimeError:
                If training produces no steps, fails to terminate
                cleanly, or produces invalid validation results.
        '''
        steps: list[dict[str, typing.Any]] = []
        last_step: core.SessionStepSummary | None = None
        try:
            for step in self.run():
                last_step = step
                steps.append(step.as_dict)
        finally:
            status = (
                self._terminal_status
                if self._terminal_status != 'RUNNING'
                else 'FAILED'
            )
            payload = {
                'schema_id': 'step_results/v0.1.0',
                'status': status,
                'steps': steps,
            }
            ctrl = artifacts.Controller[dict[str, typing.Any]](
                self.paths.step_results,
                schema_id='step_results/v0.1.0',
            )
            ctrl.persist(payload)

        # exceptions handling
        if last_step is None:
            raise RuntimeError('Training produced no steps')
        if not last_step.is_run_end:
            raise RuntimeError('Training did not terminate cleanly')
        if not (last_step.raw_metrics and last_step.raw_metrics.validation):
            raise RuntimeError('Invalid validation results')

        # return selected checkpoint metric to match RunRecord and catalog
        final_metric = self._resolve_final_entry()[1]
        if final_metric is not None:
            return float(final_metric)
        return last_step.raw_metrics.target_metrics

    @contextlib.contextmanager
    def _lifecycle_guard(self) -> typing.Iterator[None]:
        '''Map runner exit path to truthful terminal status and finalize.'''
        status: run_record.TerminalStatusLiteral = 'FAILED'
        try:
            yield
            status = (
                'COMPLETED'
                if self._current_epoch >= 0
                else 'FAILED'
            )
        except GeneratorExit:
            status = 'PRUNED'
            raise
        except KeyboardInterrupt:
            status = 'INTERRUPTED'
            raise
        except Exception:
            status = 'FAILED'
            raise
        finally:
            self._finalize_session(status)

    def _resolve_final_entry(
        self,
    ) -> tuple[pathlib.Path | None, float | None]:
        '''Resolve final checkpoint path and tracked metric cleanly.'''
        try:
            entry = self._checkpoint_catalog.final_entry
            return entry.best_fpath, entry.best_metric
        except artifacts.ArtifactError:
            return None, None

    def _finalize_session(
        self,
        status: run_record.TerminalStatusLiteral,
    ) -> None:
        '''Finalize run record, status, and session-end callbacks.'''
        self._terminal_status = status
        tracker_run_id = getattr(self.dispatcher, 'tracker_run_id', None)
        final_ckpt, final_metric = self._resolve_final_entry()

        try:
            if self._run_record is not None:
                self._run_record.finalize(
                    status=status,
                    final_checkpoint=final_ckpt,
                    selection_metric_name=self.config.metric_name,
                    selection_metric_value=final_metric,
                    tracker_run_id=tracker_run_id,
                )
        finally:
            self.dispatcher.on_session_end(status=status)

    def _save_progress(
        self,
        phase_name: str,
        *,
        is_best: bool
    ) -> None:
        '''
        Persist the current training state to disk.

        This method saves a checkpoint representing the most recently
        completed epoch for the given phase. A "*last*" checkpoint is
        always written, and a corresponding "*best*" checkpoint is
        optionally written when the current state is designated as the
        best observed so far.

        The checkpoint includes:
            - Model parameters
            - Optimizer state
            - Scheduler state
            - Minimal training metadata required for resumption

        Args:
            phase_name:
                Name of phase associated with the current state.
            is_best:
                Whether current state should also be recorded as best.
        '''
        # build checkpoint meta dict
        metric = self._current_metrics.target_metrics
        epoch = (
            self._current_epoch
            if self._current_epoch >= 0
            else self.trainer.state.progress.epoch
        )
        ckpt_meta: artifacts.CheckpointMeta = {
            'metric': metric,
            'epoch': epoch,
            'step': self.trainer.state.progress.global_step,
        }
        # always save a '*last.pt'
        last_fp = self.paths.last_checkpoint(f'{phase_name}_epoch')
        artifacts.save_checkpoint(
            model=self.trainer.model,
            fpath=last_fp,
            ckpt_meta=ckpt_meta,
            optimizer=self.trainer.optimization.optimizer,
            scheduler=self.trainer.optimization.scheduler,
        )
        self.dispatcher.on_checkpointing(last_fp)
        best_fp: pathlib.Path | None = None
        # if this is also the best, save/overwrite the '*.best.pt'
        if is_best:
            best_fp = self.paths.best_checkpoint(f'{phase_name}_epoch')
            artifacts.save_checkpoint(
                model=self.trainer.model,
                fpath=best_fp,
                ckpt_meta=ckpt_meta,
                optimizer=self.trainer.optimization.optimizer,
                scheduler=self.trainer.optimization.scheduler,
            )
            self.dispatcher.on_checkpointing(best_fp)
        self._checkpoint_catalog.record_save(
            phase_name,
            last_fpath=last_fp,
            epoch=epoch,
            best_fpath=best_fp,
            metric=metric,
        )
        self._checkpoint_catalog.persist()

    def _mark_phase_complete(self, phase_name: str) -> None:
        '''Mark `phase_name` complete and persist checkpoint catalog.'''
        self._checkpoint_catalog.mark_phase_completed(phase_name)
        self._checkpoint_catalog.persist()
