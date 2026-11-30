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

'''Study sweep configurator.'''

# standard imports
import collections.abc
import pathlib
import typing
# local imports
import landseg._constants as c
import landseg.adapters.api.configurators as configurators
import landseg.artifacts as artifacts


# ----- public classes
class StudySweepConfigurator(configurators.BaseConfigurator):
    '''Configure a study sweep session.'''

    def __init__(  # pylint: disable=too-many-arguments
        self,
        *,
        upstream_dpath: str | pathlib.Path | None = None,
        output_dpath: str | pathlib.Path | None = None,
        experiment_root: str | pathlib.Path | None = None,
        optuna_storage: str | pathlib.Path | None = None,
        sweeps_dpath: str | pathlib.Path | None = None,
        catalog_dpath: str | pathlib.Path | None = None,
        seed: int = 42,
        deterministic: bool = False,
    ):
        '''
        Initialize the study sweep configurator.

        Args:
            upstream_dpath:
                Optional directory path for upstream preparation
                outputs.
            output_dpath:
                Optional destination directory for sweep outputs.
            experiment_root:
                Optional experiment root directory for unified mode.
            optuna_storage:
                Optional Optuna storage URL or database path.
            sweeps_dpath:
                Optional directory path for persisted `SweepSummary`
                artifacts.
            catalog_dpath:
                Optional baseline catalog directory path for anchored
                sweeps.
            seed:
                Random seed for hyperparameter sampling and training.
            deterministic:
                Whether to enable PyTorch deterministic algorithms.
        '''
        super().__init__(
            'study-sweep',
            upstream_dpath=upstream_dpath,
            output_dpath=output_dpath,
            experiment_root=experiment_root,
        )

        self.study = self.cfg.study
        if optuna_storage is not None:
            self.cfg.study.sweep.storage = str(optuna_storage)
        elif self.cfg.session.output_dpath:
            self.cfg.study.sweep.storage = (
                f'sqlite:///{self.cfg.session.output_dpath}/optuna.db'
            )
        if sweeps_dpath is not None:
            self.set_sweeps_dir(sweeps_dpath)
        elif (
            not self.cfg.study.sweep.sweeps_dpath
            and self.cfg.session.output_dpath
        ):
            self.cfg.study.sweep.sweeps_dpath = str(
                artifacts.SweepPaths.from_artifacts_dir(
                    self.cfg.session.output_dpath
                ).root
            )
        if catalog_dpath is not None:
            self.set_catalog_dir(catalog_dpath)
        self.cfg.study.sweep.seed = seed
        self.set_seed(seed, deterministic=deterministic)

    @classmethod
    def from_baseline_entry(  # pylint: disable=too-many-arguments
        cls,
        entry_id: str,
        *,
        catalog_dpath: str | pathlib.Path | None = None,
        experiment_root: str | pathlib.Path | None = None,
        upstream_dpath: str | pathlib.Path | None = None,
        output_dpath: str | pathlib.Path | None = None,
        optuna_storage: str | pathlib.Path | None = None,
        sweeps_dpath: str | pathlib.Path | None = None,
        seed: int = 42,
        deterministic: bool = False,
    ) -> typing.Self:
        '''
        Construct a sweep configurator hydrated from a catalog entry.

        Loads the catalog entry JSON via `artifacts`, hydrates
        `models`, `data.specification`, `session.dataloader`,
        `session.engine`, `selection_metric`, `direction`, and
        representative `session.seed`, and sets
        `inherit_baseline=False` so subsequent fluent `.set_*()` calls
        layer cleanly without clobbering (`AC-2`, `AC-10`).

        Args:
            entry_id:
                Catalog entry identifier to anchor against.
            catalog_dpath:
                Optional explicit catalog directory path.
            experiment_root:
                Optional experiment root directory path.
            upstream_dpath:
                Optional upstream prepared dataset directory override.
            output_dpath:
                Optional session results output directory override.
            optuna_storage:
                Optional Optuna storage URI.
            sweeps_dpath:
                Optional sweep summary directory override.
            seed:
                Optuna TPE sampler seed (`study.sweep.seed`).
            deterministic:
                Whether to enable PyTorch deterministic algorithms.

        Returns:
            typing.Self:
                Configured `StudySweepConfigurator` anchored to
                `entry_id`.
        '''
        instance = cls(
            upstream_dpath=upstream_dpath,
            output_dpath=output_dpath,
            experiment_root=experiment_root,
            optuna_storage=optuna_storage,
            sweeps_dpath=sweeps_dpath,
            catalog_dpath=catalog_dpath,
            seed=seed,
            deterministic=deterministic,
        )
        cat_paths = _resolve_configurator_catalog(instance, catalog_dpath)
        entry_payload = artifacts.Controller[dict[str, typing.Any]](
            cat_paths.entry_fpath(entry_id)
        ).fetch()
        if not isinstance(entry_payload, dict):
            raise artifacts.ArtifactError(
                f'Invalid catalog entry payload for {entry_id!r}'
            )
        base_cfg_dict = _extract_entry_base_config(cat_paths, entry_payload)
        _apply_baseline_hydration(
            instance,
            entry_payload=entry_payload,
            base_cfg_dict=base_cfg_dict,
            preserve_explicit_upstream=upstream_dpath is not None,
        )
        instance.set_baseline_anchor(
            entry_id,
            catalog_dpath=cat_paths.root,
            inherit_baseline=False,
        )
        return instance

    # ----- sweep configs
    def set_sweep(
        self,
        study_name: str,
        preset_name: str,
        n_trials: int,
        direction: str = 'maximize',
        *,
        selection_metric: str | None = None,
    ) -> typing.Self:
        '''
        Set study sweep parameters.

        Args:
            study_name:
                Unique study name registered in Optuna storage.
            preset_name:
                Hyperparameter search preset identifier.
            n_trials:
                Number of optimization trials to execute.
            direction:
                Optimization direction (`'maximize'` or `'minimize'`).
            selection_metric:
                Optional validation metric name (`'iou'` or `'gem'`).

        Returns:
            typing.Self:
                Configurator instance for method chaining.

        Raises:
            ValueError:
                If `preset_name` is not a recognized sweep preset.
        '''
        if preset_name not in c.SWEEP_PRESETS:
            raise ValueError(
                f'Unknown preset: {preset_name!r}; allowed: {c.SWEEP_PRESETS}'
            )
        sweep_cfg = self.cfg.study.sweep
        sweep_cfg.study_name = study_name
        sweep_cfg.preset_name = preset_name
        sweep_cfg.n_trials = n_trials
        sweep_cfg.direction = direction
        if selection_metric is not None:
            sweep_cfg.selection_metric = selection_metric
        return self

    def set_baseline_anchor(
        self,
        entry_id: str | None,
        *,
        catalog_dpath: str | pathlib.Path | None = None,
        inherit_baseline: bool = True,
    ) -> typing.Self:
        '''
        Anchor this sweep onto a `BaselineCatalog` entry.

        Args:
            entry_id:
                Catalog entry identifier, or `None` to clear anchor.
            catalog_dpath:
                Optional catalog storage directory path override.
            inherit_baseline:
                Whether `study.run_sweep` should hydrate controlled
                model/engine sections from the anchor entry at start.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.study.sweep.baseline_entry_id = entry_id
        self.cfg.study.sweep.inherit_baseline = bool(inherit_baseline)
        if catalog_dpath is not None:
            self.set_catalog_dir(catalog_dpath)
        return self

    def set_catalog_dir(
        self,
        catalog_dpath: str | pathlib.Path,
    ) -> typing.Self:
        '''Set baseline catalog storage directory path on sweep config.'''
        self.cfg.study.sweep.catalog_dpath = str(catalog_dpath)
        return self

    def set_sweeps_dir(
        self,
        sweeps_dpath: str | pathlib.Path,
    ) -> typing.Self:
        '''Set persisted sweep summary directory path.'''
        self.cfg.study.sweep.sweeps_dpath = str(sweeps_dpath)
        return self

    def set_base_preset_ranges(
        self,
        learning_rate: tuple[float, float] | None = None,
        batch_size: tuple[int, int, int] | None = None,
    ) -> typing.Self:
        '''
        Set hyperparameter ranges for the base objectives preset.

        Args:
            learning_rate:
                Optional `(low, high)` bounds for learning rate search.
            batch_size:
                Optional `(low, high, step)` tuple for batch size.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        if learning_rate is not None:
            self.study.optimization.base.learning_rate = learning_rate
        if batch_size is not None:
            self.study.optimization.base.batch_size = batch_size
        return self

    def set_quick_preset_ranges(
        self,
        learning_rate: tuple[float, float] | None = None,
        weight_decay: tuple[float, float] | None = None,
        batch_size: tuple[int, int, int] | None = None,
        use_amp: list[bool] | None = None,
    ) -> typing.Self:
        '''
        Set hyperparameter ranges for the quick sweep preset.

        Args:
            learning_rate:
                Optional `(low, high)` bounds for learning rate search.
            weight_decay:
                Optional `(low, high)` bounds for weight decay search.
            batch_size:
                Optional `(low, high, step)` tuple for batch size.
            use_amp:
                Optional list of mixed-precision toggle choices.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        if learning_rate is not None:
            self.study.optimization.optimizer.learning_rate = learning_rate
        if weight_decay is not None:
            self.study.optimization.optimizer.weight_decay = weight_decay
        if batch_size is not None:
            self.study.optimization.throughput.batch_size = batch_size
        if use_amp is not None:
            self.study.optimization.throughput.use_amp = use_amp
        return self

    def set_capacity_preset_ranges(  # pylint: disable=too-many-arguments
        self,
        *,
        model_body: list[str] | None = None,
        base_channel: tuple[int, int, int] | None = None,
        bottleneck: list[str] | None = None,
        num_conv_blks: tuple[int, int, int] | None = None,
        num_transformer_blks: tuple[int, int, int] | None = None,
        num_heads: list[int] | None = None,
        mlp_ratio: tuple[float, float] | None = None,
        dropout: tuple[float, float] | None = None,
        attn_dropout: tuple[float, float] | None = None,
    ) -> typing.Self:
        '''
        Set hyperparameter ranges for capacity and architecture sweeps.

        Args:
            model_body:
                Optional candidate backbone identifiers.
            base_channel:
                Optional `(low, high, step)` tuple for base channels.
            bottleneck:
                Optional candidate bottleneck identifiers.
            num_conv_blks:
                Optional `(low, high, step)` tuple for conv block count.
            num_transformer_blks:
                Optional `(low, high, step)` tuple for transformer
                block count.
            num_heads:
                Optional candidate attention head counts.
            mlp_ratio:
                Optional `(low, high)` bounds for transformer MLP ratio.
            dropout:
                Optional `(low, high)` bounds for general dropout rate.
            attn_dropout:
                Optional `(low, high)` bounds for attention dropout.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        if model_body is not None:
            self.study.architecture.architecture.model_body = model_body
        if base_channel is not None:
            self.study.architecture.architecture.base_channel = base_channel
        if bottleneck is not None:
            self.study.architecture.architecture.bottleneck = bottleneck
            self.study.architecture.bottleneck.bottleneck = bottleneck
        if num_conv_blks is not None:
            self.study.architecture.bottleneck.num_conv_blocks = num_conv_blks
        if num_transformer_blks is not None:
            self.study.architecture.bottleneck.num_transformer_blocks = (
                num_transformer_blks
            )
        if num_heads is not None:
            self.study.architecture.bottleneck.num_heads = num_heads
        if mlp_ratio is not None:
            self.study.architecture.bottleneck.mlp_ratio = mlp_ratio
        if dropout is not None:
            self.study.architecture.bottleneck.dropout = dropout
        if attn_dropout is not None:
            self.study.architecture.bottleneck.attn_dropout = attn_dropout
        return self


# ----- private helpers
def _resolve_configurator_catalog(
    instance: StudySweepConfigurator,
    catalog_dpath: str | pathlib.Path | None,
) -> artifacts.CatalogPaths:
    '''Resolve `CatalogPaths` from explicit arg or `instance.cfg`.'''
    if catalog_dpath is not None:
        return artifacts.CatalogPaths(pathlib.Path(catalog_dpath))
    return artifacts.ArtifactPaths.from_config(instance.cfg).catalog


def _extract_entry_base_config(
    cat_paths: artifacts.CatalogPaths,
    entry_payload: collections.abc.Mapping[str, typing.Any],
) -> dict[str, typing.Any]:
    '''Read `resolved_config` or fall back to representative `run_record`.'''
    resolved_cfg = entry_payload.get('resolved_config')
    if isinstance(resolved_cfg, dict):
        return resolved_cfg

    rep = entry_payload.get('representative_run')
    run_rel = rep.get('run_folder') if isinstance(rep, dict) else None
    if not isinstance(run_rel, str) or not run_rel.strip():
        raise artifacts.ArtifactError(
            'Catalog entry lacks resolved_config and representative run_folder'
        )
    run_folder = (cat_paths.root / run_rel).resolve()
    run_paths = artifacts.SessionPaths.from_run_folder(run_folder)
    rec = artifacts.Controller[dict[str, typing.Any]](
        run_paths.run_record
    ).fetch()
    cfg = rec.get('identity', {}).get('config') if isinstance(rec, dict) else None
    if not isinstance(cfg, dict):
        raise artifacts.ArtifactError(
            f'Run record in {run_folder} lacks a valid config dictionary'
        )
    return cfg


def _apply_baseline_hydration(
    instance: StudySweepConfigurator,
    *,
    entry_payload: collections.abc.Mapping[str, typing.Any],
    base_cfg_dict: collections.abc.Mapping[str, typing.Any],
    preserve_explicit_upstream: bool,
) -> None:
    '''Hydrate model, data, dataloader, engine, metric, and seed.'''
    cfg = instance.cfg
    if isinstance(base_cfg_dict.get('models'), collections.abc.Mapping):
        cfg.models.update_from_dict(base_cfg_dict['models'])

    data_dict = base_cfg_dict.get('data')
    if isinstance(data_dict, collections.abc.Mapping):
        if isinstance(data_dict.get('specification'), collections.abc.Mapping):
            cfg.data.specification.update_from_dict(data_dict['specification'])
        if not preserve_explicit_upstream and not cfg.data.preparation.output_dpath:
            prep_out = (
                data_dict.get('preparation', {}).get('output_dpath')
                if isinstance(
                    data_dict.get('preparation'),
                    collections.abc.Mapping,
                )
                else None
            )
            if isinstance(prep_out, str) and prep_out:
                cfg.data.preparation.output_dpath = prep_out

    sess_dict = base_cfg_dict.get('session')
    if isinstance(sess_dict, collections.abc.Mapping):
        if isinstance(sess_dict.get('dataloader'), collections.abc.Mapping):
            cfg.session.dataloader.update_from_dict(sess_dict['dataloader'])
        if isinstance(sess_dict.get('engine'), collections.abc.Mapping):
            cfg.session.engine.update_from_dict(sess_dict['engine'])

    metric = str(entry_payload.get('selection_metric') or 'iou')
    track_mode = (
        sess_dict.get('orchestration', {})
        .get('monitor', {})
        .get('track_mode')
        if isinstance(sess_dict, collections.abc.Mapping)
        else 'max'
    )
    eff_mode = str(track_mode) if track_mode in ('min', 'max') else 'max'
    cfg.study.sweep.selection_metric = metric
    cfg.study.sweep.direction = 'minimize' if eff_mode == 'min' else 'maximize'
    cfg.session.orchestration.monitor.metric_name = metric
    cfg.session.orchestration.monitor.track_mode = eff_mode

    rep = entry_payload.get('representative_run')
    if isinstance(rep, collections.abc.Mapping) and 'seed' in rep:
        cfg.session.seed = int(rep['seed'])
