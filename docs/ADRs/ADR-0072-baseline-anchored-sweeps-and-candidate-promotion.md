# ADR-0072: Baseline-Anchored Hyperparameter Sweeps and Candidate Promotion

**Status:** Proposed<br>
**Date:** 2026-11-29<br>
**Target release:** v0.8.0<br>
**Related:**
[ADR-0026](ADR-0026-study-layer-sweep-orchestration.md),
[ADR-0044](ADR-0044-sweep-objective-presets.md),
[ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md),
[ADR-0067](ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md),
[ADR-0069](ADR-0069-first-class-module-boundary-hardening-and-subsystem-streamlining.md),
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md),
[ADR-0071](ADR-0071-reproducible-baseline-studies-and-model-catalog.md)<br>

---

## 1. Context & Problem Statement

[ADR-0071](ADR-0071-reproducible-baseline-studies-and-model-catalog.md) (`v0.7.0`)
introduced reproducible multi-seed baseline studies (`study-baseline`),
run-level provenance (`RunRecord`), an append-only model catalog
(`BaselineCatalog`), and catalog-driven Unity Catalog publication
(`mlops.register_unity_catalog_model`). It also ordered
`03_study_baseline.ipynb` ahead of `03_study_sweep.ipynb` on the methodological
ground that hyperparameter search rankings cannot be interpreted without a
seeded multi-run baseline reference.

Despite sharing the `landseg.study` package, **`study-baseline` and
`study-sweep` currently operate as disconnected islands** with no configuration,
provenance, comparison, or promotion link between them:

### 1.1. Unanchored Sweeps Drift from the Baseline Reference
* `StudySweepConfig` and `StudySweepConfigurator` have no reference to a
  `BaselineCatalogEntry` (`baseline_entry_id`). Users must manually re-specify
  `models`, `data.specification`, `session.dataloader`, `session.engine`,
  `selection_metric`, and `direction` across `configs/study_sweep.yaml` or
  `03_study_sweep.ipynb`.
* Any un-swept parameter that silently diverges from the baseline (for example,
  loss weights, conditioning, backbone width, or prepared data path) confounds
  attribution between the searched hyperparameters and accidental config drift.
* Nothing verifies that a sweep executes against the same `data_identity`
  (`prepared_splits_sha256`, `prepared_schema_sha256`) or optimizes the same
  `selection_metric` and direction as the baseline it intends to improve upon.
* Sweep analysis has no access to the baseline's cross-seed **validation**
  distribution (`mean`, `std`, and seed-matched score) to judge whether trial
  gains exceed seed-to-seed noise, nor does it record whether the sweep used a
  reduced proxy epoch schedule relative to the baseline.

### 1.2. Sweep Winners Hit a Governance Dead End
* Under ADR-0071 Invariant 7, `mlops.register_unity_catalog_model` publishes
  exclusively from `BaselineCatalog` entries (`entry_id`).
* Meanwhile, `mlops.storage.sync_optuna_study` copies `{study_name}_best.pt` to
  `artifacts/checkpoints/{study_name}_best.pt` — an uncataloged single-trial
  artifact that `mlops.registry` cannot publish.
* A single winning Optuna trial **cannot** simply be inserted into
  `BaselineCatalog` directly: sweep trials are single-seed, frequently use
  shortened proxy epoch budgets and pruning (`MedianPruner`), suffer from
  multi-trial validation selection bias ("winner's curse"), and have never been
  evaluated on the held-out `test` split.
* However, no workflow or configurator path exists to **promote** a winning (or
  analyst-selected) sweep trial into a multi-seed `study-baseline` confirmation
  run that links `supersedes`, records sweep provenance, evaluates across seeds
  on `test`, and compares held-out metrics against the anchor baseline.

### 1.3. Residual Path, Schema, and Readiness Gaps in `study` & `mlops`
* **Path ownership leaks ([ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md) Invariant 1)**:
  `execution/workflows/study_analysis.py` builds `analysis/<study_name>.json`
  from raw string literals, and `mlops/storage.py` manually constructs
  `artifacts/sweeps/<study_name>/<study_name>_summary.json` and
  `artifacts/checkpoints/{study_name}_best.pt` outside `landseg.artifacts.paths`.
* **Unversioned outputs & cloud Scratch fragility ([ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md))**:
  Neither `study_analysis` nor `sync_optuna_study` writes an `artifacts.Controller`
  schema envelope. On Databricks, Optuna SQLite lives on ephemeral driver
  scratch (`/tmp/optuna.db`); once the cluster or job task terminates, downstream
  tasks cannot reconstruct a trial's full `RootConfig` unless a self-contained
  sweep artifact is persisted on the volume.
* **Direction & pre-flight bugs**: `execute_study_analysis` hardcodes
  `ascending=False` (reversing rankings when `direction == 'minimize'`),
  `StudySweepConfig` does not validate `selection_metric` against supported
  metrics, and `'study-sweep'` has no registered suite in
  `execution/preflight/catalog.py` (causing `configurator.preflight()` in
  `03_study_sweep.ipynb` to return `BLOCKED` as an unsupported target).

---

## 2. Decision & Governing Invariants

We will link `study-sweep` and `study-baseline` into a **closed, validation-safe
experimental loop** while preserving all subsystem boundaries established in
[ADR-0069](ADR-0069-first-class-module-boundary-hardening-and-subsystem-streamlining.md),
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md),
and
[ADR-0071](ADR-0071-reproducible-baseline-studies-and-model-catalog.md):

```mermaid
flowchart LR
    PREP["Prepared Dataset<br>(splits & schema SHA-256)"]
    B0["1. Anchor Baseline<br>(study-baseline)<br>BaselineCatalogEntry E0"]
    SWP["2. Anchored Sweep<br>(study-sweep)<br>SweepSummary S1<br>(val-only vs E0 val stats)"]
    B1["3. Candidate Promotion<br>(study-baseline)<br>BaselineCatalogEntry E1<br>(multi-seed + test eval,<br>supersedes=E0)"]
    UC["4. Governed Publication<br>(mlops.registry)<br>Unity Catalog ModelVersion"]

    PREP --> B0
    B0 -- "baseline_entry_id=E0<br>(hydrates controlled cfg +<br>verifies data_identity)" --> SWP
    SWP -- "source_sweep_study=S1<br>(FixedTrial replay +<br>confirmation schedule)" --> B1
    B0 -. "compare_entries(E1, E0)<br>(held-out test delta)" .-> B1
    B1 -- "entry_id=E1<br>(optional improvement gate)" --> UC
```

| Subsystem | Responsibility |
| :--- | :--- |
| `artifacts` | Owns `SweepPaths` (`sweep_summary.json`, `trials.csv`) alongside `CatalogPaths` and `SessionPaths` |
| `configs` & `adapters` | Declarative anchor (`baseline_entry_id`) and promotion (`source_sweep_study`) fields/setters with zero `study` or `optuna` imports |
| `study` | Baseline-to-sweep hydration and parity guards, versioned `SweepSummary` persistence, `FixedTrial` candidate promotion into `run_baseline`, and catalog entry comparison |
| `execution` | Pre-flight readiness probes for `study-sweep` and promoted `study-baseline`; workflow orchestration |
| `mlops` | Thin cloud volume sync over `SweepPaths`; lineage tag forwarding and optional test-improvement gating during Unity Catalog registration |

### Invariant 1: Controlled Hypothesis Inheritance Without Schedule Clobbering
When a sweep is anchored to `baseline_entry_id` with `inherit_baseline=True`, it
will inherit the baseline's **model and task hypothesis** (`models`,
`data.specification`, `session.dataloader`, `session.engine`,
`selection_metric`, optimization `direction`, and default representative
`session.seed`) while preserving the sweep's **trial harness** (`study.*` search
spaces, `session.orchestration` trial epoch budget, `session.output_dpath`,
`device`, `trackers`, and `deterministic`). Every non-swept modeling knob is
therefore held strictly constant relative to the baseline.

### Invariant 2: Strict Data Identity and Metric Parity Across Linked Stages
An anchored sweep (`baseline_entry_id`) and a promoted baseline
(`source_sweep_study`) will both fail fast prior to training if the active
prepared dataset's `data_identity` (`prepared_splits_sha256`,
`prepared_schema_sha256`) or `selection_metric` / optimization direction differs
from the referenced catalog entry or sweep summary.

### Invariant 3: Zero Test-Split Leakage Into Sweep Ranking or Candidate Selection
Extending ADR-0071 Invariant 5, held-out `test` metrics (`entry.metrics_summary`)
will **never** be read, copied into `SweepSummary`, or exposed during
hyperparameter search, trial ranking, or candidate selection. Baseline-anchored
sweep comparisons will operate strictly against the baseline's cross-seed
**validation** metrics (`entry.runs[*]['selection_metric_value']`) and will
explicitly record `schedule_matched: bool` so proxy-epoch sweep scores are never
conflated with full-schedule baseline scores.

### Invariant 4: Single-Seed Sweep Trials Promote Only Through Multi-Seed `study-baseline`
Sweep trials will never be inserted directly into `BaselineCatalog` or published
as standalone checkpoints. To enter `BaselineCatalog` (and become eligible for
`mlops.register_unity_catalog_model`), a candidate trial must be promoted
through `study-baseline`, re-trained across `study.baseline.seeds` under the
baseline confirmation schedule, and evaluated strictly on `test`.

### Invariant 5: Self-Contained, Relocatable Sweep Envelopes (`artifacts` Ownership)
All sweep summary and trial table paths will be owned by `artifacts.SweepPaths`
and persisted as ADR-0063 single-file envelopes (`sweep_summary/v0.1.0`)
containing the seedless `base_config` and per-trial `params`. Downstream
candidate promotion will deterministically replay trial mutations via
`optuna.trial.FixedTrial` without requiring the ephemeral Optuna SQLite database
(`/tmp/optuna.db`) or pruned trial folders to remain online.

### Invariant 6: Append-Only Scientific Ledger With Optional Publication Gate
Promoted baselines will always be appended to `BaselineCatalog` (recording
`supersedes`, `source_sweep` provenance, and `'tuning_experiment'` or
`'architecture_experiment'` classification) even when held-out `test` metrics do
not beat the anchor baseline, preserving negative experimental results and
preventing duplicate reruns. Governance gating belongs at publication time via an
optional `require_improvement` check in `mlops.register_unity_catalog_model`.

---

## 3. Proposed Design

### 3.1. Canonical Sweep Paths (`artifacts`)
* Add `SweepPaths` in `src/landseg/artifacts/paths/sweep.py` and wire
  `ArtifactPaths.sweeps` (defaulting to `<exp_root>/artifacts/sweeps`,
  overridable via `study.sweep.sweeps_dpath` or `study.baseline.sweeps_dpath`):
  * `SweepPaths.study_dir(study_name)` $\rightarrow$ `<sweeps_root>/<study_name>/`
  * `SweepPaths.summary(study_name)` $\rightarrow$
    `<sweeps_root>/<study_name>/sweep_summary.json`
  * `SweepPaths.trials_table(study_name)` $\rightarrow$
    `<sweeps_root>/<study_name>/trials.csv`
* Resolve `ArtifactPaths.catalog` from `study.baseline.catalog_dpath`, falling
  back to `study.sweep.catalog_dpath` and `<exp_root>/artifacts/catalog` so
  decoupled sweep configurations locate the model catalog without setting
  `exp_root`.
* Confine `'sweep_summary.json'` and `'trials.csv'` string literals to
  `src/landseg/artifacts/` enforced via AST checks in
  `tests/unit/test_boundaries.py`.

### 3.2. Schema & Configurator Extensions (`_constants`, `configs`, `adapters`)
* **Shared constants (`_constants.py`)**:
  * Add `SUPPORTED_STUDY_METRICS: tuple[str, ...] = ('iou', 'gem')` shared by
    `StudyBaselineConfig` and `StudySweepConfig`.
  * Extend `COMPARISON_CLASSES` with `'tuning_experiment'` alongside
    `'data_baseline'`, `'framework_regression'`, and `'architecture_experiment'`.
* **`StudySweepConfig` (`configs/schema/study/sweep.py`)**:
  * Add `baseline_entry_id: str | None = None`,
    `inherit_baseline: bool = True`, `catalog_dpath: str | None = None`, and
    `sweeps_dpath: str | None = None`.
  * Validate `selection_metric` against `SUPPORTED_STUDY_METRICS` and non-blank
    optional path/ID strings.
* **`StudyBaselineConfig` (`configs/schema/study/baseline.py`)**:
  * Add `source_sweep_study: str | None = None`,
    `source_trial_number: int | None = None`,
    `sweeps_dpath: str | None = None`, and
    `use_trial_schedule: bool = False`.
  * Validate that `source_trial_number` (when provided) is a non-negative integer
    and requires `source_sweep_study` to be set.
* **Programmatic configurators (`adapters/api/configurators/`)**:
  * `StudySweepConfigurator`: add `set_baseline_anchor(entry_id, *, catalog_dpath=None, inherit_baseline=True)`
    and `set_sweeps_dir(sweeps_dpath)`, plus a convenience constructor/factory
    `from_baseline_entry(...)` that hydrates `self.cfg` via `artifacts.Controller`
    at construction time and sets `inherit_baseline=False` so subsequent fluent
    `.set_*()` overrides layer cleanly without clobbering.
  * `StudyBaselineConfigurator`: add `set_sweep_source(study_name, *, trial_number=None, sweeps_dpath=None, use_trial_schedule=False)`
    and `set_sweeps_dir(sweeps_dpath)`.
  * Neither `configs` nor `adapters` will import `landseg.study` or `optuna`.

### 3.3. Catalog Schema Evolution & Entry Comparison (`study.catalog`)
* Evolve `BaselineCatalogEntry` to `baseline_catalog_entry/v0.2.0` while keeping
  `BaselineCatalogEntry.from_dict` backward-compatible with persisted `v0.1.0`
  entries:
  * `resolved_config: dict[str, Any] | None = None`: seed-stripped resolved
    configuration copied from the group's reference `RunRecord` (making catalog
    entries self-contained for sweep hydration even if raw `results/run_XXXX`
    directories are archived). For `v0.1.0` entries where `resolved_config` is
    `None`, hydration falls back to loading the representative run's
    `RunRecord.identity['config']`.
  * `source_sweep: dict[str, Any] | None = None`: optional provenance dictionary
    populated when promoted from a sweep (`study_name`, `preset_name`,
    `trial_number`, `trial_run_id`, `trial_selection_metric_value`, `params`,
    `sweep_summary_fingerprint`, `anchor_entry_id`).
* Add pure helpers in `study.catalog`:
  * `summarize_entry_validation(entry) -> dict[str, float | int]`: computes
    cross-seed validation `mean`, `std`, `n`, and representative validation
    score strictly from `entry.runs[*]['selection_metric_value']`.
  * `compare_entries(candidate, reference) -> dict[str, Any]`: verifies matching
    `data_identity` and `evaluation_metrics`, then computes held-out `test`
    `mean_delta`, `reference_mean`, `reference_std`, paired per-seed deltas when
    seed sets overlap, and an `improved: bool` indicator honoring optimization
    direction.

### 3.4. Baseline-Anchored Sweep & `SweepSummary` Envelope (`study.sweep`, `study.analysis`)
* **Anchor resolution (`resolve_sweep_anchor`)**: Invoked before Optuna study
  creation when `config.study.sweep.baseline_entry_id` is set:
  1. Loads `entry` from `BaselineCatalog`.
  2. When `inherit_baseline=True`, copies `models`, `data.specification`,
     `session.dataloader`, and `session.engine` from `entry`'s resolved config,
     aligns `selection_metric` and `direction` (`maximize` for `track_mode='max'`,
     `minimize` for `'min'`), and sets `session.seed` to
     `entry.representative_run['seed']`.
  3. Computes active `data_identity` from `PreparationPaths` and raises
     `artifacts.ArtifactError` on any mismatch against `entry.data_identity` or
     `entry.selection_metric`.
  4. Attaches `baseline_entry_id` and `schedule_matched` (comparing session mode
     and phase epoch counts against the baseline config) to Optuna
     `study.user_attrs`.
* **Versioned `SweepSummary` (`sweep_summary/v0.1.0`)**:
  * Persisted via `artifacts.Controller` to `SweepPaths.summary(study_name)` at
    the end of `execute_study_sweep` and `execute_study_analysis`.
  * Records `study_name`, `preset_name`, `direction`, `selection_metric`,
    `study_seed`, `session_seed`, `deterministic`, `framework`, `data_identity`,
    seedless `base_config`, optional validation-only `baseline_anchor` summary
    (`entry_id`, `baseline_name`, `spec_fingerprint`, `representative_seed`,
    `representative_val_metric`, `val_summary`, `schedule_matched`),
    `trial_counts`, `best_trial`, and `ranked_trials` (fixing `rank_trials`
    direction handling for `minimize` vs `maximize`).
  * Each ranked trial records `rank`, `trial_number`, `value`, `params`,
    `run_id`, relocatable `run_folder`, `duration_sec`, and (when anchored)
    `delta_vs_baseline_mean` and `delta_vs_baseline_rep`.
* **Deterministic trial replay (`apply_trial_params`)**:
  * Reconstructs a trial's mutated `RootConfig` by deep-copying `base_config`
    and invoking `presets.resolve(preset_name)(TrialMutator(cfg), optuna.trial.FixedTrial(params))`.

### 3.5. Candidate Promotion Into `study-baseline` (`study.baseline`)
* When `config.study.baseline.source_sweep_study` is set, `study.run_baseline`
  executes `resolve_promoted_baseline_config(config)` prior to `_prepare_seed_specs`:
  1. Loads and validates `SweepSummary` (`sweep_summary/v0.1.0`) from
     `SweepPaths.summary(source_sweep_study)`.
  2. Selects `best_trial` when `source_trial_number is None`, or locates the
     requested completed `trial_number` in `ranked_trials` (raising
     `artifacts.ArtifactError` if no completed trial matches).
  3. Verifies `data_identity` parity against active `PreparationPaths` and
     `selection_metric` parity against `study.baseline.selection_metric`.
  4. Reconstructs the candidate configuration via `apply_trial_params` over
     `SweepSummary.base_config` and transfers the candidate's `models`,
     `data.specification`, `session.dataloader`, and `session.engine` onto
     `config` (preserving `config`'s confirmation `session.mode` and
     `session.orchestration` unless `use_trial_schedule=True`).
  5. Automatically populates `study.baseline.supersedes` from
     `sweep_summary.baseline_anchor['entry_id']` when `supersedes` is `None` and
     an anchor exists, and passes structured `source_sweep` provenance into
     `BaselineCatalog.append(...)`.

### 3.6. Pre-Flight Suites, MLOps Alignment, & Notebooks (`execution`, `mlops`, `notebooks`)
* **Pre-flight (`execution/preflight/`)**:
  * Register `'study-sweep'` in `SUITES` (`checkpoint_dir`, `sweeps_dir`,
    `upstream_data_prepare`, `model_body`, `prepared_blocks_state`, `hardware`,
    and conditional `baseline_anchor_ready` verifying catalog entry existence and
    prepared-data digest match when `baseline_entry_id` is set).
  * Add conditional `sweep_source_ready` probe to `'study-baseline'` verifying
    `SweepPaths.summary(source_sweep_study)` exists and has at least one
    completed trial when `source_sweep_study` is set.
* **MLOps (`mlops/storage.py`, `mlops/registry.py`)**:
  * Refactor `sync_optuna_study` and `load_study_trials` to use
    `ArtifactPaths.sweeps` (`SweepPaths`) and write `SweepSummary` via
    `study`/`artifacts.Controller`; remove the uncataloged
    `artifacts/checkpoints/{study_name}_best.pt` copy.
  * Extend `register_unity_catalog_model` to attach `supersedes_entry_id` and
    `source_sweep_*` governance tags when present, and add optional
    `require_improvement: bool = False` (returning `'SKIPPED_NO_IMPROVEMENT'` or
    raising when enabled if held-out `test` `selection_metric` mean does not
    improve over the superseded catalog entry).
* **Notebooks & recipes**:
  * Update `configs/study_sweep.yaml`, `configs/study_baseline.yaml`, and
    `configs/study_analysis.yaml` with documented optional linkage fields.
  * Update `notebooks/03_study_sweep.ipynb` and `notebooks/03_study_baseline.ipynb`
    (plus `notebooks/README*.md`) to support the three-step workflow:
    initial baseline $\rightarrow$ baseline-anchored sweep $\rightarrow$
    multi-seed candidate promotion & gated Unity Catalog publication.

---

## 4. Scope of Changes

* **`_constants` & `configs`**: Add `SUPPORTED_STUDY_METRICS`, `'tuning_experiment'`
  in `COMPARISON_CLASSES`, linkage fields on `StudySweepConfig` and
  `StudyBaselineConfig`, Hydra defaults in `configs/hydra/study/default.yaml`,
  and updated YAML recipes.
* **`artifacts`**: Add `SweepPaths` (`artifacts/paths/sweep.py`), wire
  `ArtifactPaths.sweeps` and catalog fallback in `artifacts/paths/root.py`, and
  export lazily via `landseg.artifacts`.
* **`study`**: Evolve `BaselineCatalogEntry` to `v0.2.0` (retaining `v0.1.0`
  read compatibility), add `summarize_entry_validation` and `compare_entries` in
  `study.catalog`, add `SweepSummary`, `resolve_sweep_anchor`, and
  `apply_trial_params` in `study.sweep` / `study.analysis`, and wire
  `resolve_promoted_baseline_config` into `study.baseline.run_baseline`.
* **`execution` & `adapters`**: Persist `SweepSummary` in `study_sweep.py` and
  `study_analysis.py`, register `'study-sweep'` and conditional anchor/promotion
  probes in `execution.preflight`, and add anchor/promotion fluent setters on
  `StudySweepConfigurator` and `StudyBaselineConfigurator`.
* **`mlops`**: Route `sync_optuna_study` / `load_study_trials` through
  `SweepPaths`, remove orphan `{study_name}_best.pt` copying, and add sweep
  lineage tags plus `require_improvement` gating in `register_unity_catalog_model`.
* **`notebooks`, `docs`, & `tests`**: Update `03_study_baseline.ipynb`,
  `03_study_sweep.ipynb`, EN/FR layout/structure/notebook docs, AST boundary
  checks, unit tests across `artifacts`, `configs`, `study`, `execution`,
  `adapters`, and `mlops`, and end-to-end integration test coverage for
  `baseline -> anchored sweep -> promoted baseline -> publication`.

---

## 5. Acceptance Criteria

* **AC-1 (Sweep Path Ownership)**: `'sweep_summary.json'` and `'trials.csv'`
  appear only in `src/landseg/artifacts/`, enforced by `test_boundaries.py`;
  `study_analysis` no longer writes outside `ArtifactPaths.sweeps`, and
  `sync_optuna_study` no longer writes `artifacts/checkpoints/*_best.pt`.
* **AC-2 (Controlled Baseline Hydration)**: Anchoring a sweep with
  `baseline_entry_id` and `inherit_baseline=True` hydrates `models`,
  `data.specification`, `session.dataloader`, `session.engine`,
  `selection_metric`, `direction`, and representative `session.seed` from the
  baseline while preserving the sweep's `session.orchestration` epoch schedule.
* **AC-3 (Lineage & Metric Parity Fail-Fast)**: Running an anchored sweep or a
  promoted baseline against prepared data whose `data_identity` differs from the
  referenced baseline/sweep — or with a mismatched `selection_metric` — raises
  `artifacts.ArtifactError` before any model training begins.
* **AC-4 (Strict Test-Split Isolation in Sweeps)**: `SweepSummary` contains
  validation-only `baseline_anchor` statistics derived from
  `entry.runs[*]['selection_metric_value']` and `schedule_matched: bool`, with
  zero test-split metrics read or serialized during sweep or analysis.
* **AC-5 (Self-Contained Promotion Without Live Optuna DB)**: Deleting
  `optuna.db` and individual trial `run_XXXX` folders after `study-sweep`
  completes still permits `study-baseline` with `source_sweep_study` to
  reconstruct the winning trial via `SweepSummary` (`FixedTrial` replay), train
  across `seeds`, evaluate on `test`, and persist a `BaselineCatalogEntry` with
  `supersedes` and `source_sweep` populated.
* **AC-6 (Direction-Aware Ranking)**: Both `maximize` and `minimize` sweeps rank
  trials in the correct optimization order across `SweepSummary`,
  `execute_study_analysis`, and `sync_optuna_study`, and `compare_entries`
  computes `improved` consistently with metric optimization direction.
* **AC-7 (Backward-Compatible Catalog Reader)**: `BaselineCatalog` loads both
  `baseline_catalog_entry/v0.1.0` and `baseline_catalog_entry/v0.2.0` payloads.
* **AC-8 (Pre-Flight Coverage)**: `run_preflight` supports `'study-sweep'`
  (returning `READY` on valid inputs rather than `BLOCKED` unsupported) and
  flags missing anchor catalog entries or missing source sweep summaries.
* **AC-9 (Gated Publication & Lineage Tags)**: `register_unity_catalog_model`
  tags published versions with `supersedes_entry_id` and `source_sweep_*` when
  present, and skips or rejects publication when `require_improvement=True` and
  the candidate's held-out `test` mean does not beat its `supersedes` entry.
* **AC-10 (Subsystem Import Isolation)**: `configs` and `adapters` retain zero
  imports from `landseg.study` or `optuna`, and `src/landseg/study/` retains zero
  imports from `landseg.mlops`.

---

## 6. Consequences

### Positive
* **Closed Scientific Loop**: Every hyperparameter sweep can be anchored to a
  known multi-seed reference on identical data, judged against validation seed
  noise during search, and confirmed across multiple seeds on held-out `test`
  before entering the model catalog or Unity Catalog.
* **Zero Attribution Drift**: Inheriting controlled model/task/engine settings
  from the anchor baseline guarantees that observed differences come solely from
  the swept preset parameters (and explicitly flagged schedule differences).
* **Databricks Multi-Task Resilience**: Persisting `base_config` and trial
  `params` inside `sweep_summary/v0.1.0` under `ArtifactPaths.sweeps` decouples
  downstream promotion tasks from ephemeral `/tmp/optuna.db` driver storage.
* **Unified Artifact Governance**: Eliminating ad-hoc `analysis/` JSONs and
  orphan `*_best.pt` copies brings `study-sweep` and `study-analysis` into full
  compliance with ADR-0063 and ADR-0070.

### Trade-offs & Neutral Notes
* **Confirmation Compute Cost**: Promoting a sweep winner runs $N$ full-schedule
  training seeds plus $N$ test evaluations rather than reusing the single
  proxy-budget trial checkpoint; this cost is intentional to prevent validation
  overfitting from reaching production registries.
* **Preset Determinism Requirement**: `FixedTrial` replay relies on sweep presets
  remaining pure deterministic functions of `(mutator, trial)` as already
  mandated by [ADR-0044](ADR-0044-sweep-objective-presets.md) §5.

---

## 7. Alternatives Considered

* **Insert the winning Optuna trial directly into `BaselineCatalog`**: Rejected
  because a single-seed, often reduced-epoch validation trial has no cross-seed
  variance estimate, suffers from selection bias across `n_trials`, and lacks
  held-out `test` evaluation, violating ADR-0071 Invariants 5 and 6.
* **Introduce a separate `study-promote` CLI command and configurator**: Rejected
  because candidate promotion shares the exact multi-seed execution, collision
  resumption, `test` evaluation, representative selection, and catalog append
  lifecycle of `study-baseline`; modeling promotion as a `source_sweep_study`
  hydration preamble on `study-baseline` avoids command and notebook duplication.
* **Automatically `enqueue_trial` baseline parameters into Optuna**: Deferred as
  a default behavior because reverse-mapping arbitrary `RootConfig` trees onto
  18 presets (including conditional architectural parameters and user-narrowed
  search bounds) is brittle and misleading when sweep trials use a shorter proxy
  epoch budget than the baseline (`schedule_matched=False`).
* **Reconstruct promoted trial configs solely from `results/run_XXXX/run_record.json`**:
  Rejected as the sole mechanism because trial run folders may reside on scratch
  storage or be cleaned up independently of `artifacts/sweeps/`; replaying
  `FixedTrial(params)` onto `SweepSummary.base_config` makes `sweep_summary.json`
  self-contained across decoupled cloud volumes.

---

## 8. Open Questions for Review

1. **Publication Gate Failure Mode**: When `register_unity_catalog_model(..., require_improvement=True)`
   detects that a promoted entry did not improve on held-out `test` relative to
   `entry.supersedes`, should it return a sentinel string
   (`'SKIPPED_NO_IMPROVEMENT'`, mirroring `'SKIPPED_LOCAL'` for unattended
   notebook cells) or raise a `ValueError` to fail automated CI jobs? *(Default
   proposal: return `'SKIPPED_NO_IMPROVEMENT'` unless `strict=True`, or raise by
   default — confirm preference.)*
2. **Default Anchor Seed Policy**: When `inherit_baseline=True` and the user has
   not explicitly overridden `session.seed`, we propose defaulting the sweep's
   per-trial `session.seed` to `entry.representative_run['seed']` (enabling
   exact seed-matched validation deltas alongside cross-seed mean/std). Should
   an explicit `StudySweepConfigurator(..., seed=...)` override only
   `study.sweep.seed` (TPE sampler) or both `study.sweep.seed` and
   `session.seed` when anchored?
