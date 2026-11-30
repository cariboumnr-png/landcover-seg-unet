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
Versioned `SweepSummary` envelope builder, reader, and persistence.

Public APIs:
    - `SWEEP_SUMMARY_SCHEMA_ID`: Schema identifier for sweep summaries.
    - `SweepSummary`: Immutable study sweep summary container.
    - `analyze_study`: Load study from storage and persist summary.
    - `build_sweep_summary`: Assemble validated `SweepSummary` envelope.
    - `load_sweep_summary`: Read and validate persisted `SweepSummary`.
    - `persist_sweep_artifacts`: Persist summary JSON and trials CSV.
'''

# standard imports
import copy
import dataclasses
import json
import os
import pathlib
import typing
# third-party imports
import optuna
import optuna.trial
# local imports
import landseg
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.runtime as runtime
import landseg.session as session
import landseg.study.analysis.trials as trials_mod
import landseg.study.catalog.schema as catalog_schema
import landseg.study.sweep.anchor as sweep_anchor


# ----- public constants
SWEEP_SUMMARY_SCHEMA_ID = 'sweep_summary/v0.1.0'


# ----- private constants
_REQUIRED_SUMMARY_KEYS: tuple[str, ...] = (
    'schema_id',
    'study_name',
    'preset_name',
    'direction',
    'selection_metric',
    'study_seed',
    'session_seed',
    'deterministic',
    'framework',
    'data_identity',
    'base_config',
    'baseline_anchor',
    'trial_counts',
    'best_trial',
    'ranked_trials',
    'created_at',
)


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class SweepSummary:  # pylint: disable=too-many-instance-attributes
    '''Self-contained versioned hyperparameter sweep summary envelope.'''
    study_name: str
    preset_name: str
    direction: str
    selection_metric: str
    study_seed: int
    session_seed: int | None
    deterministic: bool
    framework: dict[str, typing.Any]
    data_identity: dict[str, str | None]
    base_config: dict[str, typing.Any]
    baseline_anchor: dict[str, typing.Any] | None
    trial_counts: dict[str, int]
    best_trial: dict[str, typing.Any] | None
    ranked_trials: list[dict[str, typing.Any]]
    created_at: str
    schema_id: str = SWEEP_SUMMARY_SCHEMA_ID

    @property
    def as_dict(self) -> dict[str, typing.Any]:
        '''Return JSON-normalized deep copy of the summary envelope.'''
        return _normalize_json({
            'schema_id': self.schema_id,
            'study_name': self.study_name,
            'preset_name': self.preset_name,
            'direction': self.direction,
            'selection_metric': self.selection_metric,
            'study_seed': int(self.study_seed),
            'session_seed': self.session_seed,
            'deterministic': bool(self.deterministic),
            'framework': self.framework,
            'data_identity': self.data_identity,
            'base_config': self.base_config,
            'baseline_anchor': self.baseline_anchor,
            'trial_counts': self.trial_counts,
            'best_trial': self.best_trial,
            'ranked_trials': self.ranked_trials,
            'created_at': self.created_at,
        })

    @classmethod
    def from_dict(cls, payload: typing.Any) -> 'SweepSummary':
        '''
        Validate and deserialize a `SweepSummary` dictionary.

        Args:
            payload:
                Raw JSON dictionary loaded from `sweep_summary.json`.

        Returns:
            SweepSummary:
                Validated summary container.

        Raises:
            artifacts.ArtifactError:
                If required keys are missing or `schema_id` mismatches.
        '''
        if not isinstance(payload, dict):
            raise artifacts.ArtifactError(
                'Sweep summary payload must be a JSON object'
            )
        missing = [k for k in _REQUIRED_SUMMARY_KEYS if k not in payload]
        if missing:
            raise artifacts.ArtifactError(
                f'Sweep summary missing required fields: {missing}'
            )
        if payload.get('schema_id') != SWEEP_SUMMARY_SCHEMA_ID:
            raise artifacts.ArtifactError(
                f'Unsupported sweep summary schema_id: '
                f'{payload.get("schema_id")!r}'
            )
        if not isinstance(payload['base_config'], dict):
            raise artifacts.ArtifactError(
                'Sweep summary base_config must be a JSON object'
            )
        session_seed = payload['session_seed']
        return cls(
            schema_id=str(payload['schema_id']),
            study_name=str(payload['study_name']),
            preset_name=str(payload['preset_name']),
            direction=str(payload['direction']),
            selection_metric=str(payload['selection_metric']),
            study_seed=int(payload['study_seed']),
            session_seed=int(session_seed) if session_seed is not None else None,
            deterministic=bool(payload['deterministic']),
            framework=dict(payload['framework']),
            data_identity=dict(payload['data_identity']),
            base_config=copy.deepcopy(payload['base_config']),
            baseline_anchor=(
                copy.deepcopy(payload['baseline_anchor'])
                if isinstance(payload['baseline_anchor'], dict)
                else None
            ),
            trial_counts={
                str(k): int(v) for k, v in dict(payload['trial_counts']).items()
            },
            best_trial=(
                copy.deepcopy(payload['best_trial'])
                if isinstance(payload['best_trial'], dict)
                else None
            ),
            ranked_trials=copy.deepcopy(list(payload['ranked_trials'])),
            created_at=str(payload['created_at']),
        )


# ----- public functions
def build_sweep_summary(  # pylint: disable=too-many-arguments
    optuna_study: optuna.Study,
    config: configs.RootConfig,
    *,
    anchor: sweep_anchor.AnchorContext | None = None,
    sweeps_root: pathlib.Path | None = None,
    top_k: int | None = None,
    created_at: str | None = None,
) -> SweepSummary:
    '''
    Assemble a validated `SweepSummary` from an Optuna study and config.

    Ranks completed trials honoring optimization direction (`AC-6`),
    attaches validation-only baseline deltas when anchored (`AC-4`), and
    captures the seedless `base_config` for standalone promotion (`AC-5`).

    Args:
        optuna_study:
            Executed or loaded Optuna study instance.
        config:
            Sweep `RootConfig` instance.
        anchor:
            Optional pre-resolved `AnchorContext`; resolved automatically
            when `config.study.sweep.baseline_entry_id` is set.
        sweeps_root:
            Optional `SweepPaths.root` used to store relocatable POSIX
            trial `run_folder` paths.
        top_k:
            Optional limit on `ranked_trials` length (`None` keeps all
            completed trials).
        created_at:
            Optional ISO-8601 timestamp override.

    Returns:
        SweepSummary:
            Validated in-memory sweep summary container.
    '''
    resolved_cfg, resolved_anchor = (
        (copy.deepcopy(config), anchor)
        if anchor is not None
        else sweep_anchor.resolve_sweep_anchor(config)
    )
    preset_name, selection_metric, direction = _resolve_summary_axes(
        optuna_study,
        resolved_cfg.study.sweep,
    )
    ranked = trials_mod.rank_study_trials(
        optuna_study,
        top_k=top_k,
        ascending=direction == 'minimize',
    )
    enriched_trials = [
        _enrich_ranked_trial(
            item,
            anchor=resolved_anchor,
            sweeps_root=sweeps_root,
        )
        for item in ranked
    ]

    return SweepSummary(
        study_name=optuna_study.study_name,
        preset_name=preset_name,
        direction=direction,
        selection_metric=selection_metric,
        study_seed=int(resolved_cfg.study.sweep.seed),
        session_seed=resolved_cfg.session.seed,
        deterministic=bool(resolved_cfg.session.deterministic),
        framework={
            'landseg_version': landseg.__version__,
            'git_commit': runtime.get_git_commit(),
            'git_dirty': runtime.is_git_dirty(),
        },
        data_identity=sweep_anchor.compute_config_data_identity(resolved_cfg),
        base_config=_normalize_json(
            session.strip_seed_from_config(resolved_cfg.as_dict)
        ),
        baseline_anchor=(
            resolved_anchor.as_dict if resolved_anchor is not None else None
        ),
        trial_counts=_count_trial_states(optuna_study),
        best_trial=(
            copy.deepcopy(enriched_trials[0]) if enriched_trials else None
        ),
        ranked_trials=enriched_trials,
        created_at=created_at or catalog_schema.now_iso(),
    )


def persist_sweep_artifacts(
    summary: SweepSummary,
    optuna_study: optuna.Study | None,
    sweep_paths: artifacts.SweepPaths,
) -> dict[str, pathlib.Path | None]:
    '''
    Persist `SweepSummary` JSON envelope and optional trials CSV table.

    Args:
        summary:
            Validated `SweepSummary` envelope to persist.
        optuna_study:
            Optional Optuna study used to export `trials.csv`.
        sweep_paths:
            Canonical `artifacts.SweepPaths` handle.

    Returns:
        dict[str, pathlib.Path | None]:
            Mapping with `'summary'` and `'trials_table'` file paths.
    '''
    sweep_paths.init_study_dir(summary.study_name)
    summary_fp = sweep_paths.summary(summary.study_name)
    artifacts.Controller[dict[str, typing.Any]](
        summary_fp,
        schema_id=SWEEP_SUMMARY_SCHEMA_ID,
    ).persist(summary.as_dict)

    trials_fp: pathlib.Path | None = None
    if optuna_study is not None:
        candidate_csv = sweep_paths.trials_table(summary.study_name)
        try:
            df = optuna_study.trials_dataframe()
            df.to_csv(candidate_csv, index=False)
            trials_fp = candidate_csv
        except Exception:  # pylint: disable=broad-exception-caught
            trials_fp = None

    return {
        'summary': summary_fp,
        'trials_table': trials_fp,
    }


def load_sweep_summary(
    sweep_paths: artifacts.SweepPaths,
    study_name: str,
) -> SweepSummary:
    '''
    Load and validate a persisted `SweepSummary` from `sweep_paths`.

    Args:
        sweep_paths:
            Canonical `artifacts.SweepPaths` handle.
        study_name:
            Study identifier under `sweep_paths`.

    Returns:
        SweepSummary:
            Validated `SweepSummary` instance.

    Raises:
        artifacts.ArtifactError:
            If the summary file is missing, corrupt, or invalid.
    '''
    summary_fp = sweep_paths.summary(study_name)
    if not summary_fp.is_file():
        raise artifacts.ArtifactError(
            f'Sweep summary for {study_name!r} not found at {summary_fp}'
        )
    payload = artifacts.Controller[dict[str, typing.Any]](
        summary_fp,
        schema_id=SWEEP_SUMMARY_SCHEMA_ID,
    ).fetch()
    return SweepSummary.from_dict(payload)


def analyze_study(
    config: configs.RootConfig,
    *,
    sweep_paths: artifacts.SweepPaths,
    top_k: int | None = None,
) -> SweepSummary:
    '''
    Load an Optuna study from storage, summarize, and persist artifacts.

    Args:
        config:
            Root configuration specifying `study.sweep` settings.
        sweep_paths:
            Canonical `artifacts.SweepPaths` destination handle.
        top_k:
            Optional maximum number of ranked trials to retain.

    Returns:
        SweepSummary:
            Persisted and validated `SweepSummary` instance.
    '''
    sweep_cfg = config.study.sweep
    loaded = optuna.load_study(
        study_name=sweep_cfg.study_name,
        storage=sweep_cfg.storage,
    )
    summary = build_sweep_summary(
        loaded,
        config,
        sweeps_root=sweep_paths.root,
        top_k=top_k,
    )
    persist_sweep_artifacts(summary, loaded, sweep_paths)
    return summary


# ----- private helpers
def _resolve_summary_axes(
    optuna_study: optuna.Study,
    sweep_cfg: typing.Any,
) -> tuple[str, str, str]:
    '''Resolve `(preset_name, selection_metric, direction)` for summary.'''
    preset_name = str(
        optuna_study.user_attrs.get('preset_name') or sweep_cfg.preset_name
    )
    selection_metric = str(
        optuna_study.user_attrs.get('selection_metric')
        or sweep_cfg.selection_metric
    )
    study_dir = getattr(optuna_study, 'direction', None)
    if study_dir == optuna.study.StudyDirection.MINIMIZE:
        direction = 'minimize'
    elif study_dir == optuna.study.StudyDirection.MAXIMIZE:
        direction = 'maximize'
    else:
        fallback = sweep_cfg.direction
        direction = (
            fallback if fallback in ('minimize', 'maximize') else 'maximize'
        )
    return preset_name, selection_metric, direction


def _count_trial_states(optuna_study: optuna.Study) -> dict[str, int]:
    '''Summarize Optuna trial state counts across the study.'''
    trials = list(optuna_study.trials)
    state_cls = optuna.trial.TrialState
    return {
        'total': len(trials),
        'completed': sum(1 for t in trials if t.state == state_cls.COMPLETE),
        'pruned': sum(1 for t in trials if t.state == state_cls.PRUNED),
        'failed': sum(1 for t in trials if t.state == state_cls.FAIL),
    }


def _enrich_ranked_trial(
    trial_rec: typing.Mapping[str, typing.Any],
    *,
    anchor: sweep_anchor.AnchorContext | None,
    sweeps_root: pathlib.Path | None,
) -> dict[str, typing.Any]:
    '''Relativize `run_folder` and attach validation anchor deltas.'''
    out = dict(trial_rec)
    raw_folder = out.get('run_folder')
    if isinstance(raw_folder, str) and raw_folder and sweeps_root is not None:
        out['run_folder'] = _to_rel_posix(
            pathlib.Path(raw_folder),
            sweeps_root,
        )
    if anchor is not None:
        val = float(out['value'])
        mean_val = float(anchor.val_summary['mean'])
        rep_val = float(anchor.val_summary['representative_value'])
        out['delta_vs_baseline_mean'] = val - mean_val
        out['delta_vs_baseline_rep'] = val - rep_val
    return out


def _to_rel_posix(target: pathlib.Path, base: pathlib.Path) -> str:
    '''Express `target` relative to `base` in POSIX format when possible.'''
    resolved_target = target.resolve()
    try:
        rel_str = os.path.relpath(resolved_target, base.resolve())
    except ValueError:
        return resolved_target.as_posix()
    return pathlib.PureWindowsPath(rel_str).as_posix()


def _normalize_json(value: typing.Any) -> typing.Any:
    '''Round-trip value via JSON so all structures are JSON primitives.'''
    return json.loads(json.dumps(value, sort_keys=True, default=str))
