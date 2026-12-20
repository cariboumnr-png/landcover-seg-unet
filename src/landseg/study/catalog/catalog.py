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
Append-only baseline model catalog and cross-seed aggregation.

Public APIs:
    - `BaselineCatalog`: Append-only reader/writer over `CatalogPaths`.
    - `SelectionCandidate`: Validation-only candidate metadata.
    - `select_representative`: Pure validation-only policy selector.
'''

# standard imports
import copy
import dataclasses
import math
import os
import pathlib
import statistics
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.session as session
import landseg.study.catalog.schema as schema


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class SelectionCandidate:
    '''Validation-only candidate metadata for representative pick.'''
    seed: int
    run_id: str
    selection_metric_value: float
    track_mode: str = 'max'


# ----- public classes
class BaselineCatalog:
    '''Append-only manager for baseline study entries and summary index.'''

    def __init__(self, catalog_paths: artifacts.CatalogPaths) -> None:
        '''
        Initialize catalog manager bound to `CatalogPaths`.

        Args:
            catalog_paths:
                Canonical `artifacts.CatalogPaths` storage handle.
        '''
        self._paths = catalog_paths

    @property
    def paths(self) -> artifacts.CatalogPaths:
        '''Return bound `CatalogPaths` handle.'''
        return self._paths

    def append(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        *,
        entry_id: str,
        baseline_name: str,
        spec_fingerprint: str,
        comparison_class: str,
        representative_policy: str,
        selection_metric: str,
        evaluation_metrics: typing.Sequence[str],
        seed_evaluations: typing.Sequence[
            tuple[artifacts.SessionPaths, dict[str, float]]
        ],
        supersedes: str | None = None,
        source_sweep: dict[str, typing.Any] | None = None,
        created_at: str | None = None,
    ) -> schema.BaselineCatalogEntry:
        '''
        Validate run records, aggregate metrics, and append entry.

        Enforces ADR-0071 AC-7 and AC-8 invariants:
        - Refuses to overwrite an existing catalog entry.
        - Requires `supersedes` target to exist if specified.
        - Enforces `COMPLETED` status, unique seeds, matching
          `config_fingerprint_no_seed`, and matching `data_identity`
          across all runs in the entry.
        - Selects the representative run purely from validation metrics.

        Args:
            entry_id:
                Immutable catalog entry identifier.
            baseline_name:
                Logical baseline model or family name.
            spec_fingerprint:
                Deterministic baseline spec fingerprint.
            comparison_class:
                Comparison classification (`'data_baseline'`,
                `'framework_regression'`, `'architecture_experiment'`,
                or `'tuning_experiment'`).
            representative_policy:
                Representative seed selection policy (`'median_seed'`
                or `'best_seed'`).
            selection_metric:
                Validation metric name used for checkpoint selection.
            evaluation_metrics:
                Held-out test metric names to summarize across seeds.
            seed_evaluations:
                Sequence of `(SessionPaths, eval_metrics)` pairs.
            supersedes:
                Optional prior catalog entry identifier superseded.
            source_sweep:
                Optional sweep provenance metadata when promoted from
                a hyperparameter sweep trial.
            created_at:
                Optional ISO-8601 creation timestamp override.

        Returns:
            schema.BaselineCatalogEntry:
                Validated and persisted catalog entry.

        Raises:
            artifacts.ArtifactError:
                If append-only, lineage, status, or consistency checks
                fail.
        '''
        if not seed_evaluations:
            raise artifacts.ArtifactError(
                'Cannot append baseline catalog entry without seed runs'
            )

        entry_fp = self._paths.entry_fpath(entry_id)
        if entry_fp.exists():
            raise artifacts.ArtifactError(
                f'Catalog entry {entry_id!r} already exists at {entry_fp}; '
                'catalog is append-only'
            )

        if supersedes is not None:
            _ = self.get(supersedes)

        records = _load_and_validate_group(
            seed_evaluations,
            selection_metric=selection_metric,
            evaluation_metrics=evaluation_metrics,
        )

        # Pure validation-only selection (AC-8): pass ONLY validation values.
        candidates = [
            SelectionCandidate(
                seed=seed,
                run_id=rec.run.run_id,
                selection_metric_value=val_score,
                track_mode=_extract_track_mode(rec),
            )
            for seed, rec, val_score, _ in records
        ]
        chosen = select_representative(candidates, representative_policy)

        seed_runs, representative_dict = _build_seed_runs(
            records,
            chosen=chosen,
            catalog_root=self._paths.root,
        )

        metrics_summary = _summarize_metrics(seed_runs, evaluation_metrics)
        first_rec = records[0][1]
        raw_cfg = first_rec.identity.get('config')
        resolved_cfg = (
            session.strip_seed_from_config(dict(raw_cfg))
            if isinstance(raw_cfg, dict)
            else None
        )
        entry = schema.BaselineCatalogEntry(
            entry_id=entry_id,
            baseline_name=baseline_name,
            spec_fingerprint=spec_fingerprint,
            config_fingerprint_no_seed=first_rec.config_fingerprint_no_seed,
            comparison_class=comparison_class,
            supersedes=supersedes,
            framework=dict(first_rec.identity['framework']),
            data_identity=first_rec.data_identity,
            selection_metric=selection_metric,
            evaluation_metrics=list(evaluation_metrics),
            representative_policy=representative_policy,
            representative_run=representative_dict,
            runs=[sr.as_dict for sr in seed_runs],
            metrics_summary=metrics_summary,
            resolved_config=resolved_cfg,
            source_sweep=(
                copy.deepcopy(source_sweep)
                if source_sweep is not None
                else None
            ),
            created_at=created_at or schema.now_iso(),
        )

        self._paths.init_folders()
        ctrl = artifacts.Controller[dict[str, typing.Any]](
            entry_fp,
            schema_id=schema.ENTRY_SCHEMA_ID,
        )
        ctrl.persist(entry.as_dict)
        self.rebuild_index()
        return entry

    def get(self, entry_id: str) -> schema.BaselineCatalogEntry:
        '''
        Load and validate one catalog entry by identifier.

        Args:
            entry_id:
                Catalog entry identifier.

        Returns:
            schema.BaselineCatalogEntry:
                Validated entry record (`v0.1.0` or `v0.2.0`).

        Raises:
            artifacts.ArtifactError:
                If the entry file does not exist or fails validation.
        '''
        entry_fp = self._paths.entry_fpath(entry_id)
        if not entry_fp.is_file():
            raise artifacts.ArtifactError(
                f'Catalog entry {entry_id!r} not found at {entry_fp}'
            )
        payload = artifacts.Controller[dict[str, typing.Any]](
            entry_fp,
        ).fetch()
        return schema.BaselineCatalogEntry.from_dict(payload)

    def list_entries(self) -> list[schema.BaselineCatalogEntry]:
        '''Load all persisted catalog entries sorted by `created_at` / ID.'''
        loaded: list[schema.BaselineCatalogEntry] = []
        for entry_fp in self._paths.list_entries():
            payload = artifacts.Controller[dict[str, typing.Any]](
                entry_fp,
            ).fetch()
            loaded.append(schema.BaselineCatalogEntry.from_dict(payload))
        return sorted(loaded, key=lambda item: (item.created_at, item.entry_id))

    def resolve_entry_config(
        self,
        entry: schema.BaselineCatalogEntry,
    ) -> dict[str, typing.Any]:
        '''
        Return the seedless resolved configuration for `entry`.

        Uses `entry.resolved_config` directly on `v0.2.0+` entries and
        falls back to the representative `RunRecord` on `v0.1.0` entries.

        Args:
            entry:
                Loaded `BaselineCatalogEntry` instance.

        Returns:
            dict[str, typing.Any]:
                Deep-copied seedless resolved `RootConfig` dictionary.

        Raises:
            artifacts.ArtifactError:
                If neither `resolved_config` nor a readable
                representative `RunRecord` is available.
        '''
        if isinstance(entry.resolved_config, dict):
            return copy.deepcopy(entry.resolved_config)

        run_paths, _ = self._resolve_representative_session(entry)
        rec = session.RunRecord.from_run(run_paths)
        raw_cfg = rec.identity.get('config')
        if not isinstance(raw_cfg, dict):
            raise artifacts.ArtifactError(
                f'RunRecord in {run_paths.effective_run_folder} lacks a '
                'valid config dictionary'
            )
        return session.strip_seed_from_config(dict(raw_cfg))

    def resolve_representative_run(
        self,
        entry: schema.BaselineCatalogEntry,
    ) -> tuple[artifacts.SessionPaths, str, pathlib.Path]:
        '''
        Resolve representative session handle, relpath, and final ckpt.

        Args:
            entry:
                Loaded `BaselineCatalogEntry` instance.

        Returns:
            tuple[artifacts.SessionPaths, str, pathlib.Path]:
                Bound `SessionPaths`, recorded relative `run_folder`
                string, and existing final checkpoint path.

        Raises:
            artifacts.ArtifactError:
                If `run_folder` is missing or invalid.
            FileNotFoundError:
                If the resolved final checkpoint file does not exist.
        '''
        run_paths, run_rel = self._resolve_representative_session(entry)
        try:
            ckpt_path: pathlib.Path | None = (
                session.CheckpointCatalog.from_run(run_paths).final
            )
        except artifacts.ArtifactError:
            ckpt_path = session.RunRecord.from_run(run_paths).final_checkpoint
        if ckpt_path is None or not ckpt_path.is_file():
            raise FileNotFoundError(
                f'Final checkpoint missing for representative run '
                f'{run_paths.run_id!r} ({ckpt_path})'
            )
        return run_paths, run_rel, ckpt_path

    def _resolve_representative_session(
        self,
        entry: schema.BaselineCatalogEntry,
    ) -> tuple[artifacts.SessionPaths, str]:
        '''Validate and bind `entry.representative_run["run_folder"]`.'''
        run_rel = entry.representative_run.get('run_folder')
        if not isinstance(run_rel, str) or not run_rel.strip():
            raise artifacts.ArtifactError(
                f'Catalog entry {entry.entry_id!r} lacks representative '
                'run_folder'
            )
        run_folder = (self._paths.root / run_rel).resolve()
        if not run_folder.is_dir():
            raise artifacts.ArtifactError(
                f'Representative run folder missing for entry '
                f'{entry.entry_id!r}: {run_folder}'
            )
        return artifacts.SessionPaths.from_run_folder(run_folder), run_rel

    def rebuild_index(self) -> dict[str, typing.Any]:
        '''
        Scan `CatalogPaths.list_entries()` and rebuild catalog index.

        Returns:
            dict[str, typing.Any]:
                Persisted summary index payload.
        '''
        self._paths.init_folders()
        items = self.list_entries()
        payload: dict[str, typing.Any] = {
            'schema_id': schema.INDEX_SCHEMA_ID,
            'updated_at': schema.now_iso(),
            'count': len(items),
            'records': [item.summary_record for item in items],
        }
        artifacts.Controller[dict[str, typing.Any]](
            self._paths.index,
            schema_id=schema.INDEX_SCHEMA_ID,
        ).persist(payload)
        return payload

    def find_matching_entry(
        self,
        *,
        spec_fingerprint: str,
        data_identity: dict[str, str | None],
        framework_version: str,
    ) -> schema.BaselineCatalogEntry | None:
        '''
        Find an existing catalog entry matching spec, data, and version.

        Args:
            spec_fingerprint:
                Deterministic baseline spec fingerprint.
            data_identity:
                Prepared dataset digest dictionary.
            framework_version:
                `landseg` package version string.

        Returns:
            schema.BaselineCatalogEntry | None:
                Latest matching catalog entry if found, else `None`.
        '''
        for entry in reversed(self.list_entries()):
            if (
                entry.spec_fingerprint == spec_fingerprint
                and entry.data_identity == data_identity
                and entry.framework.get('landseg_version') == framework_version
            ):
                return entry
        return None


# ----- public functions
def select_representative(
    candidates: typing.Sequence[SelectionCandidate],
    policy: str,
) -> SelectionCandidate:
    '''
    Select representative seed solely from validation selection metrics.

    Accepts only `(seed, run_id, selection_metric_value)` tuples and has
    no structural access to test-split evaluation metrics (Invariant 5 /
    AC-8). Ties break deterministically by lowest seed.

    Args:
        candidates:
            Non-empty sequence of validation-only seed candidates.
        policy:
            Representative selection policy (`'median_seed'` or
            `'best_seed'`).

    Returns:
        SelectionCandidate:
            Winning representative seed candidate.

    Raises:
        ValueError:
            If `candidates` is empty or `policy` is unknown.
    '''
    if not candidates:
        raise ValueError('Cannot select representative from zero candidates')

    match policy:
        case 'best_seed':
            minimize = candidates[0].track_mode == 'min'
            return min(
                candidates,
                key=lambda item: (
                    item.selection_metric_value
                    if minimize
                    else -item.selection_metric_value,
                    item.seed,
                ),
            )
        case 'median_seed':
            med = statistics.median(
                item.selection_metric_value for item in candidates
            )
            return min(
                candidates,
                key=lambda item: (
                    abs(item.selection_metric_value - med),
                    item.seed,
                ),
            )
        case _:
            raise ValueError(f'Unknown representative_policy: {policy!r}')


# ----- private helpers
def _build_seed_runs(
    records: typing.Sequence[
        tuple[int, session.RunRecord, float, dict[str, float]]
    ],
    *,
    chosen: SelectionCandidate,
    catalog_root: pathlib.Path,
) -> tuple[list[schema.CatalogSeedRun], dict[str, typing.Any]]:
    '''Convert validated run records into `CatalogSeedRun` items.'''
    seed_runs: list[schema.CatalogSeedRun] = []
    representative_dict: dict[str, typing.Any] = {}
    for seed, rec, val_score, eval_scores in records:
        run_folder_rel = _to_rel_posix(
            rec.run.effective_run_folder,
            catalog_root,
        )
        ckpt_rel = rec.final_checkpoint_rel
        assert ckpt_rel is not None
        seed_run = schema.CatalogSeedRun(
            seed=seed,
            run_id=rec.run.run_id,
            run_folder=run_folder_rel,
            status=rec.status,
            config_fingerprint=rec.config_fingerprint,
            checkpoint=ckpt_rel,
            selection_metric_value=val_score,
            evaluation_metrics=eval_scores,
            tracker_run_id=rec.tracker_run_id,
            duration_sec=rec.duration_sec,
        )
        seed_runs.append(seed_run)
        if seed == chosen.seed and rec.run.run_id == chosen.run_id:
            representative_dict = {
                'run_id': seed_run.run_id,
                'run_folder': seed_run.run_folder,
                'seed': seed_run.seed,
                'selection_metric_value': seed_run.selection_metric_value,
                'checkpoint': seed_run.checkpoint,
                'tracker_run_id': seed_run.tracker_run_id,
                'duration_sec': seed_run.duration_sec,
            }
    return seed_runs, representative_dict


def _extract_track_mode(rec: session.RunRecord) -> str:
    '''Read monitor `track_mode` (`'max'` or `'min'`) from RunRecord.'''
    cfg = rec.identity.get('config')
    if isinstance(cfg, dict):
        mode = (
            cfg.get('session', {})
            .get('orchestration', {})
            .get('monitor', {})
            .get('track_mode')
        )
        if mode in ('min', 'max'):
            return str(mode)
    return 'max'


def _to_rel_posix(target: pathlib.Path, base: pathlib.Path) -> str:
    '''Express `target` relative to `base` in POSIX format when possible.'''
    try:
        rel = os.path.relpath(target.resolve(), base.resolve())
        return pathlib.PureWindowsPath(rel).as_posix()
    except ValueError:
        return target.resolve().as_posix()


def _load_and_validate_group(
    seed_evaluations: typing.Sequence[
        tuple[artifacts.SessionPaths, dict[str, float]]
    ],
    *,
    selection_metric: str,
    evaluation_metrics: typing.Sequence[str],
) -> list[tuple[int, session.RunRecord, float, dict[str, float]]]:
    '''Load run records and enforce AC-7 consistency across all seeds.'''
    records: list[
        tuple[int, session.RunRecord, float, dict[str, float]]
    ] = []
    seen_seeds: set[int] = set()
    ref_cfg_no_seed: str | None = None
    ref_data_id: dict[str, str | None] | None = None

    for run_paths, raw_eval in seed_evaluations:
        rec = session.RunRecord.from_run(run_paths)
        if rec.status != 'COMPLETED':
            raise artifacts.ArtifactError(
                f'Run {run_paths.run_id!r} has status {rec.status!r}; '
                "only 'COMPLETED' runs may join a catalog entry"
            )
        seed = rec.identity.get('seed')
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise artifacts.ArtifactError(
                f'Run {run_paths.run_id!r} missing valid integer seed'
            )
        if seed in seen_seeds:
            raise artifacts.ArtifactError(
                f'Duplicate seed {seed} in catalog entry runs'
            )
        seen_seeds.add(seed)

        if ref_cfg_no_seed is None:
            ref_cfg_no_seed = rec.config_fingerprint_no_seed
            ref_data_id = rec.data_identity
        else:
            if rec.config_fingerprint_no_seed != ref_cfg_no_seed:
                raise artifacts.ArtifactError(
                    f'Run {run_paths.run_id!r} config_fingerprint_no_seed '
                    'differs from group reference'
                )
            if rec.data_identity != ref_data_id:
                raise artifacts.ArtifactError(
                    f'Run {run_paths.run_id!r} data_identity differs from '
                    'group reference'
                )

        if rec.selection_metric_name != selection_metric:
            raise artifacts.ArtifactError(
                f'Run {run_paths.run_id!r} used selection_metric '
                f'{rec.selection_metric_name!r}, expected {selection_metric!r}'
            )
        val_score = rec.selection_metric_value
        if val_score is None:
            raise artifacts.ArtifactError(
                f'Run {run_paths.run_id!r} recorded no selection_metric_value'
            )
        ckpt_path = rec.final_checkpoint
        if ckpt_path is None or not ckpt_path.is_file():
            raise artifacts.ArtifactError(
                f'Run {run_paths.run_id!r} missing final checkpoint file'
            )

        cleaned_eval = _validate_eval_metrics(
            run_paths.run_id,
            raw_eval,
            evaluation_metrics,
        )
        records.append((seed, rec, float(val_score), cleaned_eval))

    return records


def _validate_eval_metrics(
    run_id: str | None,
    raw_eval: dict[str, float],
    evaluation_metrics: typing.Sequence[str],
) -> dict[str, float]:
    '''Validate requested finite evaluation metrics on a seed run.'''
    cleaned_eval: dict[str, float] = {}
    for metric_name in evaluation_metrics:
        if metric_name not in raw_eval:
            raise artifacts.ArtifactError(
                f'Run {run_id!r} missing evaluation metric {metric_name!r}'
            )
        score = float(raw_eval[metric_name])
        if not math.isfinite(score):
            raise artifacts.ArtifactError(
                f'Run {run_id!r} has non-finite metric '
                f'{metric_name!r}: {score!r}'
            )
        cleaned_eval[metric_name] = score
    return cleaned_eval


def _summarize_metrics(
    runs: typing.Sequence[schema.CatalogSeedRun],
    evaluation_metrics: typing.Sequence[str],
) -> dict[str, dict[str, float | int]]:
    '''Compute cross-seed mean, sample std dev, and count per metric.'''
    summary: dict[str, dict[str, float | int]] = {}
    for metric_name in evaluation_metrics:
        values = [float(r.evaluation_metrics[metric_name]) for r in runs]
        n = len(values)
        mean = float(statistics.fmean(values))
        std = float(statistics.stdev(values)) if n > 1 else 0.0
        summary[metric_name] = {'mean': mean, 'std': std, 'n': n}
    return summary
