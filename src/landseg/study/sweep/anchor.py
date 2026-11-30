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
Baseline-anchored sweep configuration hydration and FixedTrial replay.

Public APIs:
    - `AnchorContext`: Validation-only baseline reference for sweeps.
    - `apply_trial_params`: Replay preset parameters via `FixedTrial`.
    - `compute_config_data_identity`: Hash active prepared data files.
    - `resolve_sweep_anchor`: Hydrate and verify baseline-anchored sweep.
'''

# standard imports
import collections.abc
import copy
import dataclasses
import typing
# third-party imports
import optuna
import optuna.trial
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.session as session
import landseg.study.catalog as catalog
import landseg.study.sweep.mutator as sweep_mutator
import landseg.study.sweep.presets as presets


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class AnchorContext:
    '''Validation-only baseline anchor metadata attached to a sweep.'''
    entry_id: str
    baseline_name: str
    spec_fingerprint: str
    config_fingerprint_no_seed: str
    data_identity: dict[str, str | None]
    val_summary: dict[str, typing.Any]
    schedule_matched: bool

    @property
    def as_dict(self) -> dict[str, typing.Any]:
        '''Return JSON-serializable validation-only anchor summary.'''
        return {
            'entry_id': self.entry_id,
            'baseline_name': self.baseline_name,
            'spec_fingerprint': self.spec_fingerprint,
            'config_fingerprint_no_seed': self.config_fingerprint_no_seed,
            'representative_seed': int(
                self.val_summary['representative_seed']
            ),
            'representative_val_metric': float(
                self.val_summary['representative_value']
            ),
            'val_summary': copy.deepcopy(self.val_summary),
            'schedule_matched': bool(self.schedule_matched),
        }


# ----- public functions
def resolve_sweep_anchor(
    config: configs.RootConfig,
) -> tuple[configs.RootConfig, AnchorContext | None]:
    '''
    Resolve and validate an optional `BaselineCatalog` anchor for sweeps.

    When `config.study.sweep.baseline_entry_id` is configured:
    1. Loads the referenced `BaselineCatalogEntry`.
    2. When `inherit_baseline=True`, hydrates controlled modeling and
       optimization sections (`models`, `data.specification`,
       `session.dataloader`, `session.engine`, `selection_metric`,
       `direction`, and representative `session.seed`) while preserving
       the sweep's trial epoch schedule (`AC-2`).
    3. Enforces `data_identity`, `selection_metric`, and optimization
       direction parity (`AC-3`).
    4. Summarizes baseline validation statistics without reading
       held-out `test` metrics (`AC-4`).

    Args:
        config:
            Input sweep `RootConfig` instance.

    Returns:
        tuple[configs.RootConfig, AnchorContext | None]:
            Hydrated/validated copy of `config` and optional
            `AnchorContext`.

    Raises:
        artifacts.ArtifactError:
            If the catalog entry is missing or fails dataset, metric, or
            direction parity checks.
    '''
    resolved_cfg = copy.deepcopy(config)
    entry_id = resolved_cfg.study.sweep.baseline_entry_id
    if entry_id is None:
        return resolved_cfg, None

    cat_paths = _resolve_catalog_paths(resolved_cfg)
    cat = catalog.BaselineCatalog(cat_paths)
    entry = cat.get(entry_id)
    base_cfg_dict = cat.resolve_entry_config(entry)
    track_mode = _extract_config_track_mode(base_cfg_dict)
    expected_direction = 'minimize' if track_mode == 'min' else 'maximize'

    if resolved_cfg.study.sweep.inherit_baseline:
        _hydrate_controlled_sections(
            resolved_cfg,
            base_cfg_dict=base_cfg_dict,
            entry=entry,
            track_mode=track_mode,
            expected_direction=expected_direction,
        )

    active_data_id = compute_config_data_identity(resolved_cfg)
    if active_data_id != entry.data_identity:
        raise artifacts.ArtifactError(
            f'Sweep prepared data_identity {active_data_id} does not match '
            f'baseline entry {entry.entry_id!r} ({entry.data_identity})'
        )

    sweep_metric = resolved_cfg.study.sweep.selection_metric
    if sweep_metric != entry.selection_metric:
        raise artifacts.ArtifactError(
            f'Sweep selection_metric {sweep_metric!r} does not match '
            f'baseline entry {entry.entry_id!r} ({entry.selection_metric!r})'
        )
    if resolved_cfg.study.sweep.direction != expected_direction:
        raise artifacts.ArtifactError(
            f'Sweep direction {resolved_cfg.study.sweep.direction!r} '
            f'conflicts with baseline track_mode {track_mode!r} '
            f'(expected {expected_direction!r})'
        )

    resolved_cfg.session.orchestration.monitor.metric_name = sweep_metric
    resolved_cfg.session.orchestration.monitor.track_mode = track_mode

    anchor = AnchorContext(
        entry_id=entry.entry_id,
        baseline_name=entry.baseline_name,
        spec_fingerprint=entry.spec_fingerprint,
        config_fingerprint_no_seed=entry.config_fingerprint_no_seed,
        data_identity=entry.data_identity,
        val_summary=catalog.summarize_entry_validation(entry),
        schedule_matched=_is_schedule_matched(resolved_cfg, base_cfg_dict),
    )
    return resolved_cfg, anchor


def apply_trial_params(
    base_config: collections.abc.Mapping[str, typing.Any] | configs.RootConfig,
    preset_name: str,
    params: collections.abc.Mapping[str, typing.Any],
) -> configs.RootConfig:
    '''
    Deterministically replay Optuna trial parameters onto `base_config`.

    Uses `optuna.trial.FixedTrial` over `TrialMutator` so candidate
    configurations reconstruct identically from persisted `SweepSummary`
    JSON files without a live Optuna database (`AC-5`).

    Args:
        base_config:
            Base `RootConfig` or serialized `RootConfig` dictionary.
        preset_name:
            Registered sweep preset identifier used by the study.
        params:
            Sampled Optuna trial parameter mapping (`trial.params`).

    Returns:
        configs.RootConfig:
            Mutated `RootConfig` reflecting `params`.

    Raises:
        artifacts.ArtifactError:
            If `preset_name` is unknown or `params` fails `FixedTrial`
            suggestion replay.
    '''
    cfg = (
        copy.deepcopy(base_config)
        if isinstance(base_config, configs.RootConfig)
        else configs.RootConfig.from_dict(base_config)
    )
    try:
        objectives_fn = presets.resolve(preset_name)
    except (KeyError, ValueError) as err:
        raise artifacts.ArtifactError(
            f'Unknown sweep preset {preset_name!r} during trial replay'
        ) from err

    fixed_trial = optuna.trial.FixedTrial(dict(params))
    mutator = sweep_mutator.TrialMutator(cfg)
    try:
        objectives_fn(mutator, fixed_trial)  # type: ignore[arg-type]
    except (KeyError, ValueError) as err:
        raise artifacts.ArtifactError(
            f'Failed to replay trial parameters for preset {preset_name!r}: '
            f'{err}'
        ) from err

    metric_name = mutator.config.study.sweep.selection_metric
    track_mode = (
        'min' if mutator.config.study.sweep.direction == 'minimize' else 'max'
    )
    mutator.config.session.orchestration.monitor.metric_name = metric_name
    mutator.config.session.orchestration.monitor.track_mode = track_mode
    return mutator.config


def compute_config_data_identity(
    config: configs.RootConfig,
) -> dict[str, str | None]:
    '''
    Compute SHA-256 digests of prepared splits and schema on `config`.

    Args:
        config:
            Root configuration specifying dataset preparation paths.

    Returns:
        dict[str, str | None]:
            Mapping with `'prepared_splits_sha256'` and
            `'prepared_schema_sha256'`.
    '''
    art = artifacts.ArtifactPaths.from_config(config)
    try:
        prep_paths: artifacts.PreparationPaths | None = art.data_preparation
    except ValueError:
        prep_paths = None
    return session.compute_data_identity(prep_paths)


# ----- private helpers
def _resolve_catalog_paths(
    config: configs.RootConfig,
) -> artifacts.CatalogPaths:
    '''Resolve `CatalogPaths` or convert missing-root errors cleanly.'''
    try:
        return artifacts.ArtifactPaths.from_config(config).catalog
    except ValueError as err:
        raise artifacts.ArtifactError(
            f'Cannot resolve catalog directory for anchored sweep: {err}'
        ) from err


def _extract_config_track_mode(cfg_dict: typing.Mapping[str, typing.Any]) -> str:
    '''Extract monitor `track_mode` (`'max'` or `'min'`) from config dict.'''
    mode = (
        cfg_dict.get('session', {})
        .get('orchestration', {})
        .get('monitor', {})
        .get('track_mode')
    )
    return str(mode) if mode in ('min', 'max') else 'max'


def _hydrate_controlled_sections(
    target_cfg: configs.RootConfig,
    *,
    base_cfg_dict: typing.Mapping[str, typing.Any],
    entry: catalog.BaselineCatalogEntry,
    track_mode: str,
    expected_direction: str,
) -> None:
    '''Hydrate model, data spec, dataloader, engine, and metric defaults.'''
    models_dict = base_cfg_dict.get('models')
    if isinstance(models_dict, collections.abc.Mapping):
        target_cfg.models.update_from_dict(models_dict)

    data_dict = base_cfg_dict.get('data')
    if isinstance(data_dict, collections.abc.Mapping):
        spec_dict = data_dict.get('specification')
        if isinstance(spec_dict, collections.abc.Mapping):
            target_cfg.data.specification.update_from_dict(spec_dict)
        if not target_cfg.data.preparation.output_dpath:
            base_prep = (
                data_dict.get('preparation', {}).get('output_dpath')
                if isinstance(
                    data_dict.get('preparation'),
                    collections.abc.Mapping,
                )
                else None
            )
            if isinstance(base_prep, str) and base_prep:
                target_cfg.data.preparation.output_dpath = base_prep

    sess_dict = base_cfg_dict.get('session')
    if isinstance(sess_dict, collections.abc.Mapping):
        dl_dict = sess_dict.get('dataloader')
        if isinstance(dl_dict, collections.abc.Mapping):
            target_cfg.session.dataloader.update_from_dict(dl_dict)
        eng_dict = sess_dict.get('engine')
        if isinstance(eng_dict, collections.abc.Mapping):
            target_cfg.session.engine.update_from_dict(eng_dict)

    target_cfg.study.sweep.selection_metric = entry.selection_metric
    target_cfg.study.sweep.direction = expected_direction
    target_cfg.session.orchestration.monitor.metric_name = (
        entry.selection_metric
    )
    target_cfg.session.orchestration.monitor.track_mode = track_mode
    target_cfg.session.seed = int(entry.representative_run['seed'])


def _is_schedule_matched(
    sweep_cfg: configs.RootConfig,
    base_cfg_dict: typing.Mapping[str, typing.Any],
) -> bool:
    '''Return `True` when sweep trials match the baseline epoch schedule.'''
    base_sess = base_cfg_dict.get('session')
    if not isinstance(base_sess, collections.abc.Mapping):
        return False
    if base_sess.get('mode', 'continuous') != 'continuous':
        return False
    base_phases = (
        base_sess.get('orchestration', {})
        .get('curriculum', {})
        .get('single', {})
        .get('phases')
    )
    if not isinstance(base_phases, list) or not base_phases:
        return False
    base_epochs = base_phases[0].get('num_epochs')
    sweep_epochs = (
        sweep_cfg.session.orchestration.curriculum.single.phases[0].num_epochs
    )
    return base_epochs == sweep_epochs
