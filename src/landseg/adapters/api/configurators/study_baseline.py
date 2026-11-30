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

'''Baseline study configurator.'''

# standard imports
import pathlib
import typing
# local imports
import landseg.adapters.api.configurators as configurators


class StudyBaselineConfigurator(configurators.BaseConfigurator):
    '''Configure a reproducible multi-seed baseline study session.'''

    def __init__(  # pylint: disable=too-many-arguments
        self,
        *,
        upstream_dpath: str | pathlib.Path | None = None,
        output_dpath: str | pathlib.Path | None = None,
        experiment_root: str | pathlib.Path | None = None,
        catalog_dpath: str | pathlib.Path | None = None,
        sweeps_dpath: str | pathlib.Path | None = None,
        deterministic: bool = False,
    ):
        '''
        Initialize the baseline study configurator.

        Args:
            upstream_dpath:
                Optional directory path for upstream preparation
                outputs.
            output_dpath:
                Optional destination directory for training results.
            experiment_root:
                Optional experiment root directory for unified mode.
            catalog_dpath:
                Optional catalog storage directory override.
            sweeps_dpath:
                Optional sweep summary directory override for candidate
                promotion.
            deterministic:
                Whether to enable PyTorch deterministic algorithms.
        '''
        super().__init__(
            'study-baseline',
            upstream_dpath=upstream_dpath,
            output_dpath=output_dpath,
            experiment_root=experiment_root,
        )
        if catalog_dpath is not None:
            self.set_catalog_dir(catalog_dpath)
        if sweeps_dpath is not None:
            self.set_sweeps_dir(sweeps_dpath)
        self.cfg.session.deterministic = deterministic

    def set_baseline(  # pylint: disable=too-many-arguments
        self,
        name: str,
        *,
        seeds: list[int] | None = None,
        selection_metric: str | None = None,
        evaluation_metrics: list[str] | None = None,
        representative_policy: str | None = None,
        comparison_class: str | None = None,
        supersedes: str | None = None,
        allow_dirty: bool | None = None,
    ) -> typing.Self:
        '''
        Set baseline study specification fields.

        Args:
            name:
                Logical baseline model or family name.
            seeds:
                Optional ordered list of unique random seeds.
            selection_metric:
                Optional validation metric name for checkpoint choice.
            evaluation_metrics:
                Optional test-split metric list to summarize.
            representative_policy:
                Optional representative policy (`'median_seed'` or
                `'best_seed'`).
            comparison_class:
                Optional comparison classification string.
            supersedes:
                Optional prior catalog entry ID superseded by this run.
            allow_dirty:
                Optional flag allowing dirty git working tree runs.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        baseline = self.cfg.study.baseline
        baseline.name = name
        if seeds is not None:
            baseline.seeds = [int(s) for s in seeds]
        if selection_metric is not None:
            baseline.selection_metric = selection_metric
        if evaluation_metrics is not None:
            baseline.evaluation_metrics = list(evaluation_metrics)
        if representative_policy is not None:
            baseline.representative_policy = representative_policy
        if comparison_class is not None:
            baseline.comparison_class = comparison_class
        if supersedes is not None:
            baseline.supersedes = supersedes
        if allow_dirty is not None:
            baseline.allow_dirty = bool(allow_dirty)
        return self

    def set_catalog_dir(
        self,
        catalog_dpath: str | pathlib.Path,
    ) -> typing.Self:
        '''Set baseline catalog storage directory path.'''
        self.cfg.study.baseline.catalog_dpath = str(catalog_dpath)
        return self

    def set_sweeps_dir(
        self,
        sweeps_dpath: str | pathlib.Path,
    ) -> typing.Self:
        '''Set sweep summary storage directory path for promotion.'''
        self.cfg.study.baseline.sweeps_dpath = str(sweeps_dpath)
        return self

    def set_sweep_source(
        self,
        study_name: str | None,
        *,
        trial_number: int | None = None,
        sweeps_dpath: str | pathlib.Path | None = None,
        use_trial_schedule: bool = False,
    ) -> typing.Self:
        '''
        Configure candidate promotion from a persisted sweep summary.

        Args:
            study_name:
                Completed sweep study name under `sweeps_dpath`, or
                `None` to clear promotion settings.
            trial_number:
                Optional completed trial number to promote (`None`
                promotes rank-1 `best_trial`).
            sweeps_dpath:
                Optional sweep summary directory override.
            use_trial_schedule:
                Whether to adopt the sweep trial's training epoch
                schedule instead of the baseline confirmation schedule.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        baseline = self.cfg.study.baseline
        baseline.source_sweep_study = study_name
        baseline.source_trial_number = trial_number
        baseline.use_trial_schedule = bool(use_trial_schedule)
        if sweeps_dpath is not None:
            self.set_sweeps_dir(sweeps_dpath)
        return self

    def set_session_mode(
        self,
        mode: typing.Literal['continuous', 'curriculum'],
        *,
        curriculum_schema: str | None = None,
    ) -> typing.Self:
        '''
        Configure session orchestration mode (continuous or curriculum).

        Args:
            mode:
                Session training mode.
            curriculum_schema:
                Optional curriculum schema override when selecting
                `'curriculum'` mode (defaults to `'baseline'` if unset
                or `'single'`).

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.session.mode = mode
        orch = self.cfg.session.orchestration
        if mode == 'continuous':
            orch.curriculum.schema = 'single'
        else:
            orch.monitor.allow_early_stop = False
            if curriculum_schema is not None:
                orch.curriculum.schema = curriculum_schema
            elif orch.curriculum.schema == 'single':
                orch.curriculum.schema = 'baseline'
        return self

    def set_model(
        self,
        body: str,
        bottleneck: str,
        base_channel: int,
    ) -> typing.Self:
        '''Set model backbone, bottleneck architecture, and base width.'''
        self.cfg.models.model_body = body
        self.cfg.models.bottleneck = bottleneck
        self.cfg.models.set_base_channel(base_channel)
        return self

    def set_optimization(
        self,
        optimizer: typing.Literal['AdamW'],
        learning_rate: float,
        weight_decay: float,
        scheduler: typing.Literal['CosAnneal'],
    ) -> typing.Self:
        '''Set optimizer and learning-rate scheduler parameters.'''
        engine_optim = self.cfg.session.engine_optim
        engine_optim.opt_cls = optimizer
        engine_optim.lr = learning_rate
        engine_optim.weight_decay = weight_decay
        engine_optim.sched_cls = scheduler
        return self

    def set_device(self, device: str) -> typing.Self:
        '''Set target execution device.'''
        self.cfg.session.device = device
        return self

    def set_trackers(
        self,
        trackers: list[typing.Literal['tb', 'mlflow']],
        tracking_uri: str | pathlib.Path | None = None,
    ) -> typing.Self:
        '''Set experiment tracking backends and optional URI.'''
        self.cfg.session.trackers = list(trackers)
        self.cfg.session.tracking_uri = (
            str(tracking_uri) if tracking_uri else None
        )
        return self
