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
Reproducible multi-seed baseline execution and catalog registration.

Enforces clean-repo guards (unless `allow_dirty=True`), idempotency and
per-seed resumption via `artifacts.find_run_collision`, strict `'test'`
split evaluation of final checkpoints, and append-only registration into
`study.BaselineCatalog`.

Public APIs:
    - `EvaluatorBuilder`: Callable evaluating a final checkpoint.
    - `RunnerBuilder`: Callable executing one seeded training session.
    - `run_baseline`: Execute or resume a multi-seed baseline study.
'''

# standard imports
import copy
import pathlib
import typing
# local imports
import landseg
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.runtime as runtime
import landseg.session as session
import landseg.study.baseline.promote as promote
import landseg.study.catalog as catalog


# ----- public types
RunnerBuilder: typing.TypeAlias = typing.Callable[
    [configs.RootConfig],
    artifacts.SessionPaths,
]
EvaluatorBuilder: typing.TypeAlias = typing.Callable[
    [configs.RootConfig, pathlib.Path],
    dict[str, float],
]


# ----- public functions
def run_baseline(  # pylint: disable=too-many-locals
    config: configs.RootConfig,
    runner_builder: RunnerBuilder,
    evaluator_builder: EvaluatorBuilder,
    *,
    entry_id: str | None = None,
    created_at: str | None = None,
) -> catalog.BaselineCatalogEntry:
    '''
    Execute or resume a multi-seed reproducible baseline study.

    Args:
        config:
            Validated root configuration containing `study.baseline`,
            `session`, `models`, and `data` sections.
        runner_builder:
            Callback accepting a single-seed `configs.RootConfig` and
            returning the completed `artifacts.SessionPaths`.
        evaluator_builder:
            Callback accepting `(eval_config, checkpoint_fpath)` and
            returning test-split metric scalars keyed by metric name.
        entry_id:
            Optional explicit catalog entry identifier. When omitted, a
            deterministic slug incorporating the spec fingerprint prefix
            is derived.
        created_at:
            Optional ISO-8601 timestamp override for catalog entries.

    Returns:
        catalog.BaselineCatalogEntry:
            Existing matching catalog entry on full idempotent rerun, or
            newly persisted catalog entry after multi-seed evaluation.

    Raises:
        RuntimeError:
            If git working tree has uncommitted modifications while
            `config.study.baseline.allow_dirty` is `False`.
        artifacts.ArtifactError:
            If any seed run fails to record a `COMPLETED` status or a
            valid final checkpoint, or if catalog invariants fail.
    '''
    config.validate('study-baseline')
    if runtime.is_git_dirty() and not config.study.baseline.allow_dirty:
        raise RuntimeError(
            'Refusing to run baseline study on a dirty git working tree; '
            'commit changes or set study.baseline.allow_dirty=true.'
        )

    effective_cfg, source_sweep = promote.resolve_promoted_baseline_config(
        config,
    )
    baseline_cfg = effective_cfg.study.baseline

    artifact_paths = artifacts.ArtifactPaths.from_config(effective_cfg)
    catalog_paths = (
        artifacts.CatalogPaths(root=pathlib.Path(baseline_cfg.catalog_dpath))
        if baseline_cfg.catalog_dpath
        else artifact_paths.catalog
    )

    seed_specs = _prepare_seed_specs(
        effective_cfg,
        preparation_paths=artifact_paths.data_preparation,
    )
    first_seed, _, first_fp_no_seed, first_data_id = seed_specs[0]
    _ = first_seed
    seed_fingerprints = [fp for _, fp, _, _ in seed_specs]

    spec_fingerprint = _compute_spec_fingerprint(
        baseline_cfg,
        config_fp_no_seed=first_fp_no_seed,
    )

    cat = catalog.BaselineCatalog(catalog_paths)
    existing = cat.find_matching_entry(
        spec_fingerprint=spec_fingerprint,
        data_identity=first_data_id,
        framework_version=landseg.__version__,
    )
    if existing is not None and _all_runs_complete(
        artifact_paths.session.root,
        seed_fingerprints=seed_fingerprints,
        data_identity=first_data_id,
    ):
        return existing

    seed_evaluations: list[
        tuple[artifacts.SessionPaths, dict[str, float]]
    ] = []
    for seed_cfg, seed_fp, _, _ in seed_specs:
        run_paths = _execute_or_reuse_seed(
            seed_cfg,
            seed_fp=seed_fp,
            session_root=artifact_paths.session.root,
            data_identity=first_data_id,
            runner_builder=runner_builder,
        )
        final_ckpt = _resolve_completed_checkpoint(run_paths)
        eval_cfg = _build_test_eval_config(seed_cfg, final_ckpt=final_ckpt)
        eval_metrics = evaluator_builder(eval_cfg, final_ckpt)
        seed_evaluations.append((run_paths, eval_metrics))

    resolved_entry_id = _resolve_entry_id(
        cat,
        explicit_entry_id=entry_id,
        baseline_name=baseline_cfg.name,
        spec_fingerprint=spec_fingerprint,
    )

    return cat.append(
        entry_id=resolved_entry_id,
        baseline_name=baseline_cfg.name,
        spec_fingerprint=spec_fingerprint,
        comparison_class=baseline_cfg.comparison_class,
        representative_policy=baseline_cfg.representative_policy,
        selection_metric=baseline_cfg.selection_metric,
        evaluation_metrics=list(baseline_cfg.evaluation_metrics),
        seed_evaluations=seed_evaluations,
        supersedes=baseline_cfg.supersedes,
        source_sweep=source_sweep,
        created_at=created_at,
    )


# ----- private helpers
def _prepare_seed_specs(
    config: configs.RootConfig,
    *,
    preparation_paths: artifacts.PreparationPaths,
) -> list[tuple[configs.RootConfig, str, str, dict[str, str | None]]]:
    '''Build per-seed configs alongside RunRecord-aligned fingerprints.'''
    baseline_cfg = config.study.baseline
    framework_stub = {
        'landseg_version': landseg.__version__,
        'git_commit': None,
        'git_dirty': False,
    }
    specs: list[
        tuple[configs.RootConfig, str, str, dict[str, str | None]]
    ] = []
    data_identity: dict[str, str | None] | None = None

    for seed in baseline_cfg.seeds:
        seed_cfg = copy.deepcopy(config)
        seed_cfg.command = 'model-train'
        seed_cfg.session.seed = int(seed)
        seed_cfg.session.orchestration.monitor.metric_name = (
            baseline_cfg.selection_metric
        )
        identity = session.RunRecord.build_identity(
            config_dict=seed_cfg.as_dict,
            seed=int(seed),
            deterministic=seed_cfg.session.deterministic,
            environment={},
            data_identity=data_identity,
            preparation_paths=(
                preparation_paths if data_identity is None else None
            ),
            framework=framework_stub,
            started_at='1970-01-01T00:00:00',
        )
        if data_identity is None:
            data_identity = dict(identity['data_identity'])
        specs.append((
            seed_cfg,
            str(identity['config_fingerprint']),
            str(identity['config_fingerprint_no_seed']),
            data_identity,
        ))

    return specs


def _compute_spec_fingerprint(
    baseline_cfg: typing.Any,
    *,
    config_fp_no_seed: str,
) -> str:
    '''Hash seedless config and study baseline settings.'''
    return artifacts.compute_fingerprint({
        'config_fingerprint_no_seed': config_fp_no_seed,
        'baseline_name': baseline_cfg.name,
        'seeds': [int(s) for s in baseline_cfg.seeds],
        'selection_metric': baseline_cfg.selection_metric,
        'evaluation_metrics': list(baseline_cfg.evaluation_metrics),
        'representative_policy': baseline_cfg.representative_policy,
        'comparison_class': baseline_cfg.comparison_class,
        'supersedes': baseline_cfg.supersedes,
    })


def _all_runs_complete(
    session_root: pathlib.Path,
    *,
    seed_fingerprints: list[str],
    data_identity: dict[str, str | None],
) -> bool:
    '''Return True when every seed matches an active COMPLETED run.'''
    return all(
        artifacts.find_run_collision(
            fp,
            session_root,
            success_status='COMPLETED',
            data_identity=data_identity,
        ) is not None
        for fp in seed_fingerprints
    )


def _execute_or_reuse_seed(
    seed_cfg: configs.RootConfig,
    *,
    seed_fp: str,
    session_root: pathlib.Path,
    data_identity: dict[str, str | None],
    runner_builder: RunnerBuilder,
) -> artifacts.SessionPaths:
    '''Reuse an active COMPLETED run matching `seed_fp` or run training.'''
    colliding_run_id = artifacts.find_run_collision(
        seed_fp,
        session_root,
        success_status='COMPLETED',
        data_identity=data_identity,
    )
    if colliding_run_id is not None:
        return artifacts.SessionPaths.open_run(session_root, colliding_run_id)
    return runner_builder(seed_cfg)


def _resolve_completed_checkpoint(
    run_paths: artifacts.SessionPaths,
) -> pathlib.Path:
    '''Verify COMPLETED run record status and locate final checkpoint.'''
    rec = session.RunRecord.from_run(run_paths)
    if rec.status != 'COMPLETED':
        raise artifacts.ArtifactError(
            f'Run {run_paths.run_id!r} ended with status {rec.status!r}; '
            "expected 'COMPLETED'"
        )
    ckpt = rec.final_checkpoint
    if ckpt is not None and ckpt.is_file():
        return ckpt
    return session.CheckpointCatalog.from_run(run_paths).final


def _build_test_eval_config(
    seed_cfg: configs.RootConfig,
    *,
    final_ckpt: pathlib.Path,
) -> configs.RootConfig:
    '''Build an evaluation config bound strictly to the `'test'` split.'''
    eval_cfg = copy.deepcopy(seed_cfg)
    eval_cfg.command = 'model-evaluate'
    eval_cfg.session.evaluation.checkpoint = str(final_ckpt)
    eval_cfg.session.evaluation.split = 'test'
    return eval_cfg


def _resolve_entry_id(
    cat: catalog.BaselineCatalog,
    *,
    explicit_entry_id: str | None,
    baseline_name: str,
    spec_fingerprint: str,
) -> str:
    '''Return explicit `entry_id` or derive a unique deterministic slug.'''
    if explicit_entry_id is not None:
        return explicit_entry_id
    base = f'{baseline_name}__{spec_fingerprint[:12]}'
    if not cat.paths.entry_fpath(base).exists():
        return base
    idx = 2
    while cat.paths.entry_fpath(f'{base}_{idx}').exists():
        idx += 1
    return f'{base}_{idx}'
