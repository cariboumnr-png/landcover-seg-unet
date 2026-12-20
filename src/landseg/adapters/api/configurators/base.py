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

'''Base configurator class for command execution.'''

# standard imports
import pathlib
import typing
# local imports
import landseg.adapters.api.api as api
import landseg.artifacts as artifacts
import landseg.configs as configs
from landseg.runtime import validator as val

class BaseConfigurator:
    '''Base configurator for execution commands.'''

    def __init__(
        self,
        command: str,
        *,
        upstream_dpath: str | pathlib.Path | None = None,
        output_dpath: str | pathlib.Path | None = None,
        experiment_root: str | pathlib.Path | None = None,
    ):
        '''
        Initialize the configurator.

        Supports both:
        1. Canonical decoupled mode: Explicitly passing destination
           output and upstream input directories. No experiment root
           is inferred or required, so stages may live on unrelated
           storage volumes.
        2. Auxiliary unified mode: Passing an optional
           `experiment_root` that auto-populates all stage inputs and
           outputs under `<exp_root>/artifacts/...`,
           `<exp_root>/sessions`, and `<exp_root>/predictions`.
           Explicit `upstream_dpath` or `output_dpath` overrides the
           derived paths.

        Args:
            command:
                Target execution command name.
            upstream_dpath:
                Optional directory path for direct upstream inputs.
            output_dpath:
                Optional destination directory path for command outputs.
            experiment_root:
                Optional experiment root directory used to populate all
                canonical stage directories.
        '''
        # init a default RootConfig instance
        self.cfg = configs.RootConfig()
        self.cfg.command = command

        if experiment_root is not None:
            resolved_root = self._require_dir(experiment_root, writable=True)
            self.cfg.execution.exp_root = resolved_root
            ps = artifacts.ArtifactPaths(root=pathlib.Path(resolved_root))

            dt_cfg = self.cfg.data
            dt_cfg.world_grid.output_dpath = str(ps.world_grid.root)
            dt_cfg.harmonization.output_dpath = str(ps.data_harmonization.root)
            dt_cfg.ingestion.output_dpath = str(ps.data_ingestion.root)
            dt_cfg.preparation.output_dpath = str(ps.data_preparation.root)
            self.cfg.session.output_dpath = str(ps.session.root)
            self.cfg.inference.output_dpath = str(ps.predictions.root)
            self.cfg.inference.catalog_dpath = str(ps.catalog.root)
            self.cfg.study.baseline.catalog_dpath = str(ps.catalog.root)
            self.cfg.study.baseline.sweeps_dpath = str(ps.sweeps.root)
            self.cfg.study.sweep.catalog_dpath = str(ps.catalog.root)
            self.cfg.study.sweep.sweeps_dpath = str(ps.sweeps.root)

        if upstream_dpath is not None:
            self.set_upstream(self._require_dir(upstream_dpath))
        if output_dpath is not None:
            self.set_output(self._require_dir(output_dpath, writable=True))

    @property
    def running_root_config(self) -> configs.RootConfig:
        '''Return validated `RootConfig` for the active command.'''
        match self.cfg.command:
            case 'world-grid':
                self.cfg.data.world_grid.validate()
            case 'data-harmonize':
                self.cfg.data.harmonization.validate()
            case 'data-ingest':
                self.cfg.data.ingestion.validate()
            case 'data-prepare':
                self.cfg.data.preparation.validate()
            case 'model-evaluate':
                self.cfg.models.validate()
                self.cfg.session.validate(mode='evaluate')
            case 'model-predict':
                self.cfg.inference.validate()
            case 'model-train' | 'diagnose-overfit':
                self.cfg.models.validate()
                self.cfg.session.validate()
            case 'study-baseline':
                self.cfg.models.validate()
                self.cfg.session.validate(mode='baseline')
                self.cfg.study.baseline.validate()
            case 'study-sweep':
                self.cfg.models.validate()
                self.cfg.session.validate()
                self.cfg.study.validate()
            case 'study-analysis':
                self.cfg.study.sweep.validate()
        return self.cfg

    @classmethod
    def from_experiment_root(
        cls,
        experiment_root: str | pathlib.Path,
        **kwargs: typing.Any,
    ) -> typing.Self:
        '''
        Create configurator instance populated from an experiment root.

        Convenience factory populating canonical stage subdirectories
        under `<exp_root>/artifacts/...`, `<exp_root>/sessions`, and
        `<exp_root>/predictions`.

        Args:
            experiment_root:
                Root experiment directory path.
            **kwargs:
                Additional keyword arguments forwarded to `__init__`.

        Returns:
            typing.Self:
                Configured instance initialized with experiment root.
        '''
        return cls(experiment_root=experiment_root, **kwargs)

    def preflight(self, strict: bool = False) -> typing.Any:
        '''
        Run pre-flight diagnostic validation for configured command.

        Args:
            strict:
                Whether to enforce strict pre-flight validation mode.

        Returns:
            typing.Any:
                Pre-flight validation report or list of reports.
        '''
        return api.run_preflight(self.cfg, self.cfg.command, strict=strict)

    # ----- shared methods for configuring runtime sessions
    def set_output(self, output_dpath: str | pathlib.Path) -> typing.Self:
        '''Set destination output directory for the active command.'''
        dpath_str = str(output_dpath)
        match self.cfg.command:
            case 'world-grid':
                self.cfg.data.world_grid.output_dpath = dpath_str
            case 'data-harmonize':
                self.cfg.data.harmonization.output_dpath = dpath_str
            case 'data-ingest':
                self.cfg.data.ingestion.output_dpath = dpath_str
            case 'data-prepare':
                self.cfg.data.preparation.output_dpath = dpath_str
            case (
                'model-train' |
                'study-baseline' |
                'study-sweep' |
                'diagnose-overfit' |
                'model-evaluate'
            ):
                self.cfg.session.output_dpath = dpath_str
            case 'model-predict':
                self.cfg.inference.output_dpath = dpath_str
        return self

    def set_scratch(self, scratch_dpath: str | pathlib.Path) -> typing.Self:
        '''Set fast scratch storage directory path for execution.'''
        self.cfg.execution.scratch_dir = self._require_dir(
            scratch_dpath, writable=True
        )
        return self

    def set_upstream(self, upstream_dpath: str | pathlib.Path) -> typing.Self:
        '''Set upstream input directory path for the active command.'''
        dpath_str = str(upstream_dpath)
        match self.cfg.command:
            case 'world-grid':
                pass
            case 'data-harmonize':
                self.cfg.data.world_grid.output_dpath = dpath_str
            case 'data-ingest':
                self.cfg.data.harmonization.output_dpath = dpath_str
            case 'data-prepare':
                self.cfg.data.ingestion.output_dpath = dpath_str
            case (
                'model-train' |
                'study-baseline' |
                'study-sweep' |
                'diagnose-overfit' |
                'model-evaluate' |
                'model-predict'
            ):
                self.cfg.data.preparation.output_dpath = dpath_str
        return self

    def set_data_loading(
        self,
        batch_size: int,
        patch_size: int
    ) -> typing.Self:
        '''
        Set dataloader batch and patch sizes.

        Args:
            batch_size:
                Number of samples per training or evaluation batch.
            patch_size:
                Spatial side length in pixels for extracted patches.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.session.dataloader.batch_size = batch_size
        self.cfg.session.dataloader.patch_size = patch_size
        return self

    def set_domain_source(
        self,
        category_domain: str | None,
        continuous_domain: str | None,
    ) -> typing.Self:
        '''
        Set categorical and continuous domain source identifiers.

        Args:
            category_domain:
                Name of the categorical domain ID field, or None.
            continuous_domain:
                Name of the continuous domain vector field, or None.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.data.specification.domain_ids_name = category_domain
        self.cfg.data.specification.domain_vec_name = continuous_domain
        return self

    def set_tasks(
        self,
        logit_adjust_alpha: float,
        exclude_classes: dict[str, list[int]] | None,
        loss_weights: dict[str, float],
        head_weights: dict[str, float] | None = None,
    ) -> typing.Self:
        '''
        Set engine task targets, exclusions, and loss weights.

        Args:
            logit_adjust_alpha:
                Temperature factor for prior logit adjustment.
            exclude_classes:
                Optional mapping from task head name to excluded class
                IDs.
            loss_weights:
                Mapping of loss component names (e.g., `'focal'`,
                `'dice'`, `'spectral'`, `'total_var'`, `'ecological'`)
                to scalar weights.
            head_weights:
                Optional mapping from task head name to loss weight.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.session.engine_exec.logit_adjust_alpha = logit_adjust_alpha
        self.cfg.session.engine_tasks.excluded_cls = exclude_classes
        self.cfg.session.engine_tasks.head_weights = head_weights
        losses = self.cfg.session.engine_tasks.loss_configs
        losses.focal.weight = loss_weights.get('focal', 0.5)
        losses.dice.weight = loss_weights.get('dice', 0.5)
        losses.spectral.weight = loss_weights.get('spectral', 1e-3)
        losses.tv.weight = loss_weights.get('total_var', 1e-4)
        losses.ecological.weight = loss_weights.get('ecological', 0.0)
        return self

    def set_runtime(
        self,
        max_epochs: int,
        active_heads: list[str] | None,
        patience_epoch: int | None,
        track_heads: dict[str, float] | None,
    ) -> typing.Self:
        '''
        Set training runtime curriculum and monitoring behaviour.

        Args:
            max_epochs:
                Maximum number of epochs for the curriculum phase.
            active_heads:
                Optional list of head names active during the phase.
            patience_epoch:
                Optional early-stopping patience in epochs.
            track_heads:
                Optional mapping of tracked head names to monitoring
                weights.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        orchestration = self.cfg.session.orchestration
        orchestration.curriculum.single.phases[0].num_epochs = max_epochs
        orchestration.curriculum.single.phases[0].active_heads = active_heads
        orchestration.monitor.patience = patience_epoch
        orchestration.monitor.track_heads = track_heads
        return self

    def set_device(self, device: str) -> typing.Self:
        '''Set target execution device.'''
        if self.cfg.command == 'model-predict':
            self.cfg.inference.device = device
        else:
            self.cfg.session.device = device
        return self

    def set_seed(
        self,
        seed: int,
        deterministic: bool = False,
    ) -> typing.Self:
        '''
        Set random seed and deterministic execution mode for session.

        Args:
            seed:
                Non-negative integer seed for runtime RNGs and loaders.
            deterministic:
                Whether to enable PyTorch deterministic algorithms.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.session.seed = seed
        self.cfg.session.deterministic = deterministic
        return self

    @staticmethod
    def _require_dir(
        path: str | pathlib.Path | None,
        *,
        writable: bool = False,
    ) -> str:
        '''Require path to a directory (optionally writable).'''
        return str(val.require_dir(path, writable=writable))
