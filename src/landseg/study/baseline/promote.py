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
Candidate promotion from persisted `SweepSummary` into `study-baseline`.

Public APIs:
    - `resolve_promoted_baseline_config`: Hydrate baseline from a sweep.
'''

# standard imports
import copy
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.study.analysis as analysis
import landseg.study.sweep.anchor as sweep_anchor


# ----- public functions
def resolve_promoted_baseline_config(
    config: configs.RootConfig,
) -> tuple[configs.RootConfig, dict[str, typing.Any] | None]:
    '''
    Hydrate a `study-baseline` config from a completed sweep trial.

    When `config.study.baseline.source_sweep_study` is unset, returns a
    deep copy of `config` and `None`. Otherwise:
    1. Loads `SweepSummary` (`sweep_summary/v0.1.0`) from `SweepPaths`.
    2. Selects `best_trial` (or explicit `source_trial_number`).
    3. Enforces `data_identity` and `selection_metric` parity (`AC-3`).
    4. Replays candidate parameters via `apply_trial_params` over
       `SweepSummary.base_config` without touching Optuna SQLite or
       ephemeral trial `run_XXXX` folders (`AC-5`).
    5. Transfers candidate model, data specification, dataloader, and
       engine settings onto `config` while preserving `config`'s
       confirmation training schedule unless `use_trial_schedule=True`.
    6. Populates `supersedes` from `summary.baseline_anchor` when unset.

    Args:
        config:
            Validated `study-baseline` `RootConfig` instance.

    Returns:
        tuple[configs.RootConfig, dict[str, typing.Any] | None]:
            Hydrated `RootConfig` and `source_sweep` provenance dict.

    Raises:
        artifacts.ArtifactError:
            If the sweep summary or requested trial is missing, or if
            dataset or metric parity checks fail.
    '''
    promoted_cfg = copy.deepcopy(config)
    study_name = promoted_cfg.study.baseline.source_sweep_study
    if study_name is None:
        return promoted_cfg, None

    sweep_paths = _resolve_sweep_paths(promoted_cfg)
    summary = analysis.load_sweep_summary(sweep_paths, study_name)
    trial = _select_completed_trial(
        summary,
        promoted_cfg.study.baseline.source_trial_number,
    )

    candidate = sweep_anchor.apply_trial_params(
        summary.base_config,
        summary.preset_name,
        trial['params'],
    )
    if not promoted_cfg.data.preparation.output_dpath:
        cand_prep = candidate.data.preparation.output_dpath
        if cand_prep:
            promoted_cfg.data.preparation.output_dpath = cand_prep

    active_data_id = sweep_anchor.compute_config_data_identity(promoted_cfg)
    if active_data_id != summary.data_identity:
        raise artifacts.ArtifactError(
            f'Baseline prepared data_identity {active_data_id} does not '
            f'match sweep {study_name!r} ({summary.data_identity})'
        )

    base_metric = promoted_cfg.study.baseline.selection_metric
    if base_metric != summary.selection_metric:
        raise artifacts.ArtifactError(
            f'Baseline selection_metric {base_metric!r} does not match '
            f'sweep {study_name!r} ({summary.selection_metric!r})'
        )

    _apply_candidate_sections(promoted_cfg, candidate, summary.direction)

    if (
        promoted_cfg.study.baseline.supersedes is None
        and summary.baseline_anchor is not None
    ):
        promoted_cfg.study.baseline.supersedes = str(
            summary.baseline_anchor['entry_id']
        )

    source_sweep = _build_source_sweep_provenance(
        summary,
        trial=trial,
        use_trial_schedule=promoted_cfg.study.baseline.use_trial_schedule,
    )
    return promoted_cfg, source_sweep


# ----- private helpers
def _resolve_sweep_paths(
    config: configs.RootConfig,
) -> artifacts.SweepPaths:
    '''Resolve `SweepPaths` or raise `ArtifactError` if unconfigured.'''
    try:
        return artifacts.ArtifactPaths.from_config(config).sweeps
    except ValueError as err:
        raise artifacts.ArtifactError(
            f'Cannot resolve sweeps directory for promotion: {err}'
        ) from err


def _select_completed_trial(
    summary: analysis.SweepSummary,
    trial_number: int | None,
) -> dict[str, typing.Any]:
    '''Locate rank-1 best trial or explicit completed `trial_number`.'''
    if trial_number is None:
        if summary.best_trial is None:
            raise artifacts.ArtifactError(
                f'Sweep {summary.study_name!r} has no completed trials to '
                'promote'
            )
        return copy.deepcopy(summary.best_trial)

    for item in summary.ranked_trials:
        if int(item['trial_number']) == int(trial_number):
            return copy.deepcopy(item)
    raise artifacts.ArtifactError(
        f'Completed trial {trial_number} not found in sweep '
        f'{summary.study_name!r}'
    )


def _apply_candidate_sections(
    promoted_cfg: configs.RootConfig,
    candidate: configs.RootConfig,
    direction: str,
) -> None:
    '''Transfer candidate hypothesis sections onto `promoted_cfg`.'''
    promoted_cfg.models = copy.deepcopy(candidate.models)
    promoted_cfg.data.specification = copy.deepcopy(
        candidate.data.specification
    )
    promoted_cfg.session.dataloader = copy.deepcopy(
        candidate.session.dataloader
    )
    promoted_cfg.session.engine = copy.deepcopy(candidate.session.engine)

    if promoted_cfg.study.baseline.use_trial_schedule:
        promoted_cfg.session.mode = 'continuous'
        promoted_cfg.session.orchestration = copy.deepcopy(
            candidate.session.orchestration
        )

    track_mode = 'min' if direction == 'minimize' else 'max'
    promoted_cfg.session.orchestration.monitor.metric_name = (
        promoted_cfg.study.baseline.selection_metric
    )
    promoted_cfg.session.orchestration.monitor.track_mode = track_mode


def _build_source_sweep_provenance(
    summary: analysis.SweepSummary,
    *,
    trial: typing.Mapping[str, typing.Any],
    use_trial_schedule: bool,
) -> dict[str, typing.Any]:
    '''Build JSON-serializable `source_sweep` provenance dictionary.'''
    return {
        'study_name': summary.study_name,
        'preset_name': summary.preset_name,
        'direction': summary.direction,
        'trial_number': int(trial['trial_number']),
        'trial_run_id': trial.get('run_id'),
        'trial_selection_metric_value': float(trial['value']),
        'params': copy.deepcopy(dict(trial['params'])),
        'sweep_summary_fingerprint': artifacts.compute_fingerprint(
            summary.as_dict
        ),
        'anchor_entry_id': (
            str(summary.baseline_anchor['entry_id'])
            if summary.baseline_anchor is not None
            else None
        ),
        'use_trial_schedule': bool(use_trial_schedule),
    }
