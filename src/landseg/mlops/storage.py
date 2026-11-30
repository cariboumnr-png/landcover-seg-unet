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
MLOps storage, experiment path, and cloud volume resolution utilities.

Provides precedence-based resolution of experiment root workspaces
across cloud volumes (e.g., Unity Catalog Volumes `/Volumes/...`),
local POSIX paths, and environment variables. Also manages safe
Optuna storage connection strings and synchronization between driver
scratch and persistent volumes.

Public APIs:
    - `load_study_trials`: Load persisted sweep trials or summary.
    - `resolve_exp_root`: Resolve experiment root path across contexts.
    - `resolve_optuna_storage`: Resolve environment-safe Optuna URI.
    - `sync_optuna_study`: Persist Optuna study trials to storage.
    - `validate_output_root`: Validate user-designated output root.
'''

# standard imports
import os
import pathlib
import typing
# third-party imports
import optuna
import pandas
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.runtime as runtime
import landseg.study as study


# ----- public functions
def resolve_exp_root(
    exp_root: str | pathlib.Path | None = None,
    default: str | pathlib.Path = './experiment',
    *,
    env_var: str = 'LANDSEG_EXP_ROOT',
    create_if_missing: bool = False,
    dbutils: typing.Any = None,
) -> pathlib.Path:
    '''
    Resolve experiment root path across local, CI, and Databricks.

    Evaluation precedence:
    1. Explicit `exp_root` argument if provided and non-empty.
    2. Databricks widget or `dbutils` parameter if available
       (`output_root` or `exp_root`).
    3. Dedicated environment variable (`LANDSEG_OUTPUT_ROOT`,
       `LANDSEG_EXP_ROOT`, or fallback `EXP_ROOT`).
    4. Fallback default (`./experiment`).

    Args:
        exp_root:
            Optional explicit directory path.
        default:
            Fallback directory if no other source is configured.
        env_var:
            Environment variable name to check.
        create_if_missing:
            If `True`, automatically create the directory hierarchy.
        dbutils:
            Optional explicit `dbutils` handle.

    Returns:
        pathlib.Path:
            Resolved experiment root directory.
    '''
    if exp_root is not None and str(exp_root).strip():
        target = pathlib.Path(str(exp_root).strip())
    else:
        db = runtime.get_dbutils(dbutils)
        widget_val: str | None = None
        if db is not None and hasattr(db, 'widgets'):
            for wname in ('output_root', 'exp_root'):
                try:
                    wval = db.widgets.get(wname)
                    if wval and str(wval).strip():
                        widget_val = str(wval).strip()
                        break
                except Exception:  # pylint: disable=broad-exception-caught
                    pass

        if widget_val:
            target = pathlib.Path(widget_val)
        else:
            env_val = (
                os.environ.get('LANDSEG_OUTPUT_ROOT') or
                os.environ.get(env_var) or
                os.environ.get('EXP_ROOT')
            )
            if env_val and env_val.strip():
                target = pathlib.Path(env_val.strip())
            else:
                target = pathlib.Path(default)

    target = target.expanduser()
    if create_if_missing:
        target.mkdir(parents=True, exist_ok=True)
    return target


def validate_output_root(
    path: str | pathlib.Path | None,
    *,
    probe_write: bool = True,
    dbutils: typing.Any = None,
) -> pathlib.Path:
    '''
    Validate a user-designated session output root directory.

    Enforces cloud filesystem safety policies:
    1. Rejects empty or missing output paths (with actionable guidance).
    2. Blocks Databricks `/Workspace/...` paths because workspace files
       cannot store binary checkpoints (`.pt`) due to flush limits.
    3. On Databricks clusters, enforces Unity Catalog Volume paths
       (`/Volumes/...`) or cluster scratch (`/local_disk0`).
    4. Probes directory writability (via probe file creation and
       removal) before heavy computation is committed.

    Args:
        path:
            Output directory string or `pathlib.Path`.
        probe_write:
            If `True`, verifies filesystem writability by writing and
            deleting a sentinel probe file.
        dbutils:
            Optional explicit `dbutils` handle.

    Returns:
        pathlib.Path:
            Validated output directory path.

    Raises:
        ValueError:
            If path is empty, has an invalid format, or points to
            disallowed storage.
        PermissionError:
            If target directory is not writable.
    '''
    _ = dbutils
    raw_str = ''
    if path is not None:
        raw_str = str(path).strip()

    if not raw_str:
        # Check env var fallback for headless CI parity
        env_val = (
            os.environ.get('LANDSEG_OUTPUT_ROOT') or
            os.environ.get('LANDSEG_EXP_ROOT')
        )
        if env_val and env_val.strip():
            raw_str = env_val.strip()

    if not raw_str:
        raise ValueError(
            "Output root path is empty. Please set the 'output_root' widget "
            "(or 'LANDSEG_OUTPUT_ROOT' environment variable) to a writable "
            "Unity Catalog Volume path (e.g. '/Volumes/<catalog>/<schema>/<volume>/<dir>') "
            "or local directory before proceeding."
        )

    norm_path = raw_str.replace('\\', '/')

    # Guard 1: Reject /Workspace paths
    if norm_path.startswith('/Workspace') or norm_path.startswith('Workspace/'):
        raise ValueError(
            f"Invalid output location '{raw_str}': Databricks Workspace files "
            "(/Workspace/...) cannot store model checkpoint binaries (.pt) due to "
            "Databricks workspace filesystem flush restrictions. "
            "Please use a Unity Catalog Volume (/Volumes/<catalog>/<schema>/<volume>/<dir>) "
            "or local cluster scratch (/local_disk0)."
        )

    # Guard 2: Enforce UC Volumes or local scratch when running on Databricks
    if runtime.is_databricks():
        valid_prefixes = ('/Volumes/', '/local_disk0', '/tmp')
        if not any(norm_path.startswith(prefix) for prefix in valid_prefixes):
            raise ValueError(
                f"Invalid output location '{raw_str}' for Databricks runtime. "
                "Session outputs must be written to a Unity Catalog Volume "
                "('/Volumes/<catalog>/<schema>/<volume>/...') or cluster scratch "
                "('/local_disk0')."
            )

    target = pathlib.Path(raw_str).expanduser()

    # Guard 3: Writability probe
    if probe_write:
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe_file = target / '.landseg_probe'
            probe_file.write_text('probe', encoding='utf-8')
            probe_file.unlink(missing_ok=True)
        except Exception as err:
            raise PermissionError(
                f"Output directory '{target}' is not writable: {err}. "
                "Please verify volume existence and write permissions."
            ) from err

    return target


def resolve_optuna_storage(
    storage: str | None = None,
    default: str | None = None,
    *,
    widget_name: str = 'optuna_storage',
    dbutils: typing.Any = None,
) -> str:
    '''
    Resolve safe Optuna storage backend URI across runtimes.

    SQLite on shared cloud storage (DBFS or Unity Catalog Volumes)
    lacks robust POSIX file locking and can corrupt trial databases.
    When running on Databricks without an explicit remote RDBMS URI,
    this helper routes SQLite to driver storage (`/tmp/optuna.db`).

    Args:
        storage:
            Optional explicit storage connection string.
        default:
            Optional custom default storage string.
        widget_name:
            Widget parameter name to inspect when in Databricks.
        dbutils:
            Optional explicit dbutils handle.

    Returns:
        str:
            Environment-safe Optuna storage connection URI.
    '''
    if storage is not None:
        return storage

    db = runtime.get_dbutils(dbutils)
    if default is not None:
        fallback = default
    elif runtime.is_databricks():
        fallback = 'sqlite:////tmp/optuna.db'
    else:
        fallback = 'sqlite:///optuna.db'

    if db is not None and hasattr(db, 'widgets'):
        try:
            widget_val = db.widgets.get(widget_name)
            if widget_val:
                return widget_val
        except Exception:  # pylint: disable=broad-exception-caught
            pass

    env_storage = os.environ.get('LANDSEG_OPTUNA_STORAGE')
    if env_storage:
        return env_storage

    return fallback


def sync_optuna_study(  # pylint: disable=too-many-arguments
    study_name: str,
    exp_root: str | pathlib.Path | None = None,
    *,
    output_dpath: str | pathlib.Path | None = None,
    sweeps_dpath: str | pathlib.Path | None = None,
    config: configs.RootConfig | None = None,
    storage: str | None = None,
    top_k: int | None = None,
    dbutils: typing.Any = None,
) -> dict[str, typing.Any]:
    '''
    Synchronize Optuna sweep study artifacts to persistent storage.

    Persists a canonical `SweepSummary` (`sweep_summary/v0.1.0`) and
    `trials.csv` through `artifacts.SweepPaths` without writing
    uncataloged single-trial checkpoints (`AC-1`).

    Args:
        study_name:
            Identifier of the Optuna study to synchronize.
        exp_root:
            Optional persistent experiment root directory.
        output_dpath:
            Optional parent artifacts destination directory.
        sweeps_dpath:
            Optional explicit `SweepPaths` root directory override.
        config:
            Optional sweep `RootConfig` providing base config and anchor
            context.
        storage:
            Optional Optuna storage connection URI.
        top_k:
            Optional limit on ranked trials (`None` retains all
            completed trials).
        dbutils:
            Optional explicit `dbutils` handle.

    Returns:
        dict[str, typing.Any]:
            Summary dictionary recording persisted artifact paths and
            best-trial metrics.
    '''
    sweep_paths, resolved_root = _resolve_sync_sweep_paths(
        exp_root=exp_root,
        output_dpath=output_dpath,
        sweeps_dpath=sweeps_dpath,
        config=config,
        dbutils=dbutils,
    )
    resolved_storage = resolve_optuna_storage(storage, dbutils=dbutils)
    loaded_study = optuna.load_study(
        study_name=study_name,
        storage=resolved_storage,
    )
    effective_cfg = _build_sync_config(
        study_name=study_name,
        resolved_storage=resolved_storage,
        loaded_study=loaded_study,
        config=config,
        resolved_root=resolved_root,
    )

    summary = study.build_sweep_summary(
        loaded_study,
        effective_cfg,
        sweeps_root=sweep_paths.root,
        top_k=top_k,
    )
    written = study.persist_sweep_artifacts(summary, loaded_study, sweep_paths)
    return _format_sync_response(
        summary,
        resolved_storage=resolved_storage,
        written=written,
    )


def load_study_trials(
    exp_root: str | pathlib.Path | None = None,
    study_name: str = 'study_base_test',
    *,
    sweeps_dpath: str | pathlib.Path | None = None,
    dbutils: typing.Any = None,
) -> typing.Any:
    '''
    Load persisted study trials dataframe or summary from volume.

    Args:
        exp_root:
            Optional experiment root directory.
        study_name:
            Identifier of the study to load.
        sweeps_dpath:
            Optional explicit `SweepPaths` directory override.
        dbutils:
            Optional explicit `dbutils` handle.

    Returns:
        typing.Any:
            Loaded `pandas.DataFrame` trials table or parsed
            `SweepSummary` dictionary.

    Raises:
        FileNotFoundError:
            If neither study trials CSV nor summary JSON exists.
    '''
    sweep_paths = (
        artifacts.SweepPaths(pathlib.Path(sweeps_dpath))
        if sweeps_dpath is not None
        else artifacts.ArtifactPaths.from_exp_root(
            resolve_exp_root(exp_root, dbutils=dbutils)
        ).sweeps
    )
    csv_path = sweep_paths.trials_table(study_name)
    json_path = sweep_paths.summary(study_name)

    if csv_path.is_file():
        return pandas.read_csv(csv_path)

    if json_path.is_file():
        return study.load_sweep_summary(sweep_paths, study_name).as_dict

    raise FileNotFoundError(
        f'No persisted study records found for {study_name!r} under '
        f'{sweep_paths.study_dir(study_name)}'
    )


# ----- private helpers
def _resolve_sync_sweep_paths(
    *,
    exp_root: str | pathlib.Path | None,
    output_dpath: str | pathlib.Path | None,
    sweeps_dpath: str | pathlib.Path | None,
    config: configs.RootConfig | None,
    dbutils: typing.Any,
) -> tuple[artifacts.SweepPaths, pathlib.Path | None]:
    '''Resolve destination `SweepPaths` and optional `exp_root`.'''
    if sweeps_dpath is not None:
        return artifacts.SweepPaths(pathlib.Path(sweeps_dpath)), None
    if output_dpath is not None:
        return artifacts.SweepPaths.from_artifacts_dir(output_dpath), None
    if config is not None:
        try:
            return artifacts.ArtifactPaths.from_config(config).sweeps, None
        except ValueError:
            pass
    resolved_root = resolve_exp_root(exp_root, dbutils=dbutils)
    return (
        artifacts.ArtifactPaths.from_exp_root(resolved_root).sweeps,
        resolved_root,
    )


def _build_sync_config(
    *,
    study_name: str,
    resolved_storage: str,
    loaded_study: optuna.Study,
    config: configs.RootConfig | None,
    resolved_root: pathlib.Path | None,
) -> configs.RootConfig:
    '''Prepare a `RootConfig` aligned with `loaded_study` attributes.'''
    if config is not None:
        return config
    cfg = configs.RootConfig(command='study-sweep')
    if resolved_root is not None:
        cfg.execution.exp_root = str(resolved_root)
    cfg.study.sweep.study_name = study_name
    cfg.study.sweep.storage = resolved_storage
    attrs = loaded_study.user_attrs
    if isinstance(attrs.get('preset_name'), str):
        cfg.study.sweep.preset_name = str(attrs['preset_name'])
    if isinstance(attrs.get('selection_metric'), str):
        cfg.study.sweep.selection_metric = str(attrs['selection_metric'])
    if attrs.get('direction') in ('minimize', 'maximize'):
        cfg.study.sweep.direction = str(attrs['direction'])
    if isinstance(attrs.get('baseline_entry_id'), str):
        cfg.study.sweep.baseline_entry_id = str(attrs['baseline_entry_id'])
    return cfg


def _format_sync_response(
    summary: study.SweepSummary,
    *,
    resolved_storage: str,
    written: typing.Mapping[str, pathlib.Path | None],
) -> dict[str, typing.Any]:
    '''Print synchronization banner and return summary metadata.'''
    summary_fp = written['summary']
    trials_fp = written['trials_table']
    best_trial = summary.best_trial
    print(
        f'[SWEEP SYNC] Optuna study {summary.study_name!r} synchronized:\n'
        f'- Total trials: {summary.trial_counts["total"]} | '
        f'Best value: {best_trial["value"] if best_trial else None}\n'
        f'- Summary persisted: {summary_fp}\n'
        f'- Trials table: {trials_fp}'
    )
    return {
        'study_name': summary.study_name,
        'storage': resolved_storage,
        'total_trials': summary.trial_counts['total'],
        'best_trial_number': (
            best_trial['trial_number'] if best_trial is not None else None
        ),
        'best_value': best_trial['value'] if best_trial is not None else None,
        'best_params': (
            dict(best_trial['params']) if best_trial is not None else {}
        ),
        'baseline_anchor': summary.baseline_anchor,
        'summary_file': str(summary_fp) if summary_fp is not None else None,
        'trials_csv': str(trials_fp) if trials_fp is not None else None,
    }
