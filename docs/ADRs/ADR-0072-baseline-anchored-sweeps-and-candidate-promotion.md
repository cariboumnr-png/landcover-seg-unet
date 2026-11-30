# ADR-0072: Baseline-Anchored Hyperparameter Sweeps and Candidate Promotion

**Status:** Accepted — Implemented<br>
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

Prior to this ADR,
[ADR-0071](ADR-0071-reproducible-baseline-studies-and-model-catalog.md) (`v0.7.0`)
established reproducible multi-seed baseline studies (`study-baseline`),
run-level provenance (`RunRecord`), an append-only model catalog
(`BaselineCatalog`), and catalog-driven Unity Catalog publication
(`mlops.register_unity_catalog_model`), ordering `03_study_baseline.ipynb` ahead
of `03_study_sweep.ipynb` so hyperparameter searches could be judged against a
seeded baseline reference.

Despite sharing the `landseg.study` package, **`study-baseline` and
`study-sweep` operated as disconnected islands** with no configuration,
provenance, comparison, or promotion link between them:

### 1.1. Unanchored Sweeps Drifted from the Baseline Reference
* `StudySweepConfig` and `StudySweepConfigurator` had no reference to a
  `BaselineCatalogEntry` (`baseline_entry_id`). Users had to manually re-specify
  `models`, `data.specification`, `session.dataloader`, `session.engine`,
  `selection_metric`, and `direction` across `configs/study_sweep.yaml` or
  `03_study_sweep.ipynb`.
* Any un-swept parameter that diverged from the baseline (such as loss weights,
  conditioning, backbone width, or prepared data path) confounded attribution
  between searched hyperparameters and unintended configuration drift.
* Nothing verified that a sweep executed against the same `data_identity`
  (`prepared_splits_sha256`, `prepared_schema_sha256`) or optimized the same
  `selection_metric` and direction as its target baseline.
* Sweep analysis had no access to the baseline's cross-seed **validation**
  distribution (`mean`, `std`, and representative score) to gauge whether trial
  gains exceeded seed-to-seed noise, nor did it record whether trials used a
  shortened proxy epoch schedule relative to the baseline.

### 1.2. Sweep Winners Hit a Governance Dead End
* Under ADR-0071 Invariant 7, `mlops.register_unity_catalog_model` published
  exclusively from `BaselineCatalog` entries (`entry_id`), while
  `mlops.storage.sync_optuna_study` copied `{study_name}_best.pt` to
  `artifacts/checkpoints/{study_name}_best.pt` — an uncataloged single-trial
  checkpoint that `mlops.registry` could not publish.
* A single winning Optuna trial could not be inserted into `BaselineCatalog`
  directly: sweep trials are single-seed, frequently use shortened proxy epoch
  budgets and pruning (`MedianPruner`), suffer from multi-trial validation
  selection bias, and are never evaluated on the held-out `test` split.
* However, no workflow or configurator path existed to **promote** a selected
  sweep trial into a multi-seed `study-baseline` confirmation run linking
  `supersedes`, recording sweep provenance, evaluating across seeds on `test`,
  and comparing held-out metrics against the anchor baseline.

### 1.3. Residual Path, Schema, and Readiness Gaps in `study` & `mlops`
* **Path ownership leaks ([ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md) Invariant 1)**:
  `execution/workflows/study_analysis.py` built `analysis/<study_name>.json`
  from raw string literals, and `mlops/storage.py` manually constructed
  `artifacts/sweeps/<study_name>/<study_name>_summary.json` and
  `artifacts/checkpoints/{study_name}_best.pt` outside `landseg.artifacts.paths`.
* **Unversioned outputs & cloud scratch fragility ([ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md))**:
  Neither `study_analysis` nor `sync_optuna_study` persisted a versioned
  `artifacts.Controller` envelope. On Databricks, Optuna SQLite lived on
  ephemeral driver scratch (`/tmp/optuna.db`), preventing downstream tasks from
  reconstructing a trial's full `RootConfig` once the driver terminated.
* **Direction & pre-flight gaps**: `execute_study_analysis` hardcoded
  `ascending=False` (reversing rankings when `direction == 'minimize'`),
  `StudySweepConfig` did not validate `selection_metric` against supported study
  metrics, and `'study-sweep'` had no registered suite in
  `execution/preflight/catalog.py` (returning `BLOCKED` on `preflight()`).

---

## 2. Decision & Governing Invariants

This ADR links `study-sweep` and `study-baseline` into a **closed,
validation-safe experimental loop** covering baseline anchoring, versioned sweep
envelopes, deterministic `FixedTrial` candidate promotion, held-out `test`
comparison, and gated Unity Catalog publication.

Subsystem ownership follows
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
| `artifacts` | Schema-owned `SweepPaths` (`sweep_summary.json`, `trials.csv`) alongside `CatalogPaths` and `SessionPaths` |
| `configs` & `adapters` | Pure-stdlib config hydration, `runtime.validator`-backed schema checks, and anchor/promotion configurators with zero `study` or `optuna` imports |
| `session` | Top-level lazy exports for `compute_data_identity` and `strip_seed_from_config` |
| `study` | Baseline-to-sweep hydration and parity guards, `SweepSummary` persistence, `FixedTrial` candidate promotion into `run_baseline`, and catalog entry comparison |
| `execution` | Pre-flight readiness suites and lineage probes for `study-sweep` and promoted `study-baseline`; workflow dispatch |
| `mlops` | `SweepPaths`-backed volume synchronization; lineage tag forwarding and optional held-out `test` improvement gating during registration |

### Invariant 1: Controlled Hypothesis Inheritance Without Schedule Clobbering
When a sweep is anchored to `baseline_entry_id` with `inherit_baseline=True` (or
via `StudySweepConfigurator.from_baseline_entry`), it inherits the baseline's
**model and task hypothesis** (`models`, `data.specification`,
`session.dataloader`, `session.engine`, `selection_metric`, optimization
`direction`, and default representative `session.seed`) while preserving the
sweep's **trial harness** (`study.*` search spaces, `session.orchestration`
trial epoch budget, `session.output_dpath`, `device`, `trackers`, and
`deterministic`). Every non-swept modeling parameter remains strictly constant
relative to the baseline.

### Invariant 2: Strict Data Identity and Metric Parity Across Linked Stages
Both an anchored sweep (`baseline_entry_id`) and a promoted baseline
(`source_sweep_study`) fail fast prior to training if the active prepared
dataset's `data_identity` (`prepared_splits_sha256`, `prepared_schema_sha256`)
or `selection_metric` / optimization direction differs from the referenced
catalog entry or sweep summary.

### Invariant 3: Zero Test-Split Leakage Into Sweep Ranking or Candidate Selection
Extending ADR-0071 Invariant 5, held-out `test` metrics (`entry.metrics_summary`)
are never read, copied into `SweepSummary`, or exposed during hyperparameter
search, trial ranking, or candidate selection. Baseline-anchored sweep
comparisons operate strictly against the baseline's cross-seed **validation**
metrics (`entry.runs[*]['selection_metric_value']`) and record
`schedule_matched: bool` so proxy-epoch sweep scores are never conflated with
full-schedule baseline scores.

### Invariant 4: Single-Seed Sweep Trials Promote Only Through Multi-Seed `study-baseline`
Sweep trials are never inserted directly into `BaselineCatalog` or published as
standalone checkpoints. Entering `BaselineCatalog` (and becoming eligible for
`mlops.register_unity_catalog_model`) requires promoting a candidate trial
through `study-baseline`, retraining across `study.baseline.seeds` under the
confirmation schedule, and evaluating strictly on `test`.

### Invariant 5: Self-Contained, Relocatable Sweep Envelopes (`artifacts` Ownership)
All sweep summary and trial table paths are owned by `artifacts.SweepPaths` and
persisted as ADR-0063 single-file envelopes (`sweep_summary/v0.1.0`) containing
the seedless `base_config` and per-trial `params`. Downstream promotion
replays trial mutations deterministically via `optuna.trial.FixedTrial` without
requiring the ephemeral Optuna SQLite database (`/tmp/optuna.db`) or individual
trial run folders to remain online.

### Invariant 6: Append-Only Scientific Ledger With Optional Publication Gate
Promoted baselines are always appended to `BaselineCatalog` (recording
`supersedes`, `source_sweep` provenance, and `'tuning_experiment'` or
`'architecture_experiment'` classification) even when held-out `test` metrics do
not beat the anchor baseline, preserving negative experimental outcomes and
preventing duplicate reruns. Governance gating occurs at publication time via
`require_improvement` in `mlops.register_unity_catalog_model`.

---

## 3. Implemented Design

### 3.1. Canonical Sweep Paths (`artifacts`)
* **`SweepPaths` (`artifacts.paths.sweep`)**: Declares `<sweeps_root>/<study_name>/`,
  `sweep_summary.json`, and `trials.csv` with path-traversal validation on
  `study_name`, plus `SweepPaths.from_artifacts_dir`.
* **Root path integration (`artifacts.paths.root`)**: `ArtifactPaths.sweeps`
  resolves from `study.sweep.sweeps_dpath`, `study.baseline.sweeps_dpath`, or
  `<exp_root>/artifacts/sweeps`, while `ArtifactPaths.catalog` falls back across
  `study.baseline.catalog_dpath`, `study.sweep.catalog_dpath`, and
  `<exp_root>/artifacts/catalog`. AST checks in `tests/unit/test_boundaries.py`
  confine `'sweep_summary.json'` and `'trials.csv'` literals to
  `src/landseg/artifacts/`.

### 3.2. Schema Hydration, Validation & Configurators (`_constants`, `configs`, `adapters`)
* **Shared constants & linkage schemas**: `_constants.py` defines
  `SUPPORTED_STUDY_METRICS = ('iou', 'gem')` and adds `'tuning_experiment'` to
  `COMPARISON_CLASSES`. `StudySweepConfig` (`baseline_entry_id`,
  `inherit_baseline`, `catalog_dpath`, `sweeps_dpath`) and `StudyBaselineConfig`
  (`source_sweep_study`, `source_trial_number`, `sweeps_dpath`,
  `use_trial_schedule`) validate all primitive constraints through
  `BaseConfigSection.val` (`runtime.validator`).
* **Pure-stdlib hydration (`configs.schema.base`, `configs.schema.root`)**:
  `BaseConfigSection.update_from_dict` and `RootConfig.from_dict` reconstruct
  nested dataclass registries, phase lists, and search-space tuples directly in
  standard-library Python without importing `omegaconf`, `landseg.study`, or
  `optuna`.
* **Programmatic configurators (`adapters.api.configurators`)**:
  `StudySweepConfigurator` exposes `from_baseline_entry(...)`,
  `set_baseline_anchor(...)`, `set_catalog_dir(...)`, and `set_sweeps_dir(...)`
  (`from_baseline_entry` hydrates controlled sections via `artifacts.Controller`
  and sets `inherit_baseline=False` so subsequent fluent `.set_*()` calls layer
  cleanly; `study.sweep.seed` seeds Optuna's `TPESampler` while `session.seed`
  defaults to the baseline's representative seed unless overridden via
  `.set_seed(...)`). `StudyBaselineConfigurator` exposes
  `set_sweep_source(...)` and `set_sweeps_dir(...)`.

### 3.3. Catalog Schema Evolution & Entry Comparison (`study.catalog`)
* **`BaselineCatalogEntry` `v0.2.0` (`study.catalog.schema`, `study.catalog.catalog`)**:
  Persists `baseline_catalog_entry/v0.2.0` envelopes carrying seed-stripped
  `resolved_config` and optional `source_sweep` provenance while retaining full
  read compatibility with `v0.1.0` entries (`BaselineCatalog.resolve_entry_config`
  falls back to the representative run's `RunRecord` when `resolved_config` is
  `None`).
* **Validation summary & held-out comparison (`study.catalog.compare`)**:
  `summarize_entry_validation` computes cross-seed validation `mean`, `std`,
  `n`, and representative value strictly from
  `entry.runs[*]['selection_metric_value']`. `compare_entries` verifies matching
  `data_identity` and computes held-out `test` `mean_delta`, paired
  `per_seed_deltas`, and direction-aware `improved` flags across shared metrics.

### 3.4. Baseline-Anchored Sweeps & `SweepSummary` Envelopes (`study.sweep`, `study.analysis`)
* **Anchor hydration & guards (`study.sweep.anchor`)**: `resolve_sweep_anchor`
  hydrates controlled sections when `inherit_baseline=True`, enforces
  `data_identity` and `selection_metric` / direction parity against the active
  `PreparationPaths`, and records `baseline_entry_id` and `schedule_matched` on
  Optuna `study.user_attrs`. `apply_trial_params` replays preset mutations onto
  a deep-copied `RootConfig` via `optuna.trial.FixedTrial`.
* **Direction-aware ranking & `SweepSummary` (`study.analysis`)**:
  `rank_trials` and `rank_study_trials` honor `'minimize'` vs `'maximize'`
  ordering. `build_sweep_summary`, `persist_sweep_artifacts`, `load_sweep_summary`,
  and `analyze_study` persist `sweep_summary/v0.1.0` envelopes and `trials.csv`
  under `SweepPaths`, recording validation-only `baseline_anchor` summaries and
  per-trial `delta_vs_baseline_mean` / `delta_vs_baseline_rep` without touching
  held-out `test` metrics.

### 3.5. Candidate Promotion Into `study-baseline` (`study.baseline`)
* **`resolve_promoted_baseline_config` (`study.baseline.promote`)**: Invoked at
  the start of `study.run_baseline` when `source_sweep_study` is configured.
  Loads `SweepSummary`, selects `best_trial` (or an explicit completed
  `source_trial_number`), verifies `data_identity` and `selection_metric`
  parity, reconstructs the candidate configuration via `apply_trial_params`
  while preserving `config`'s confirmation schedule (unless
  `use_trial_schedule=True`), auto-populates `supersedes` from
  `baseline_anchor['entry_id']` when unset, and forwards `source_sweep`
  provenance into `BaselineCatalog.append`.

### 3.6. Pre-Flight Readiness & Catalog-Driven Publication (`execution`, `mlops`)
* **Pre-flight suites (`execution.preflight`)**: Registers `'study-sweep'` in
  `SUITES` (`checkpoint_dir`, `sweeps_dir`, `upstream_data_prepare`,
  `baseline_anchor_ready`, `model_body`, `prepared_blocks_state`, and hardware
  probes) and adds `sweep_source_ready` to `'study-baseline'`.
* **Sweep sync & gated registration (`mlops.storage`, `mlops.registry`)**:
  `sync_optuna_study` and `load_study_trials` read and write exclusively through
  `SweepPaths` and `SweepSummary` (removing uncataloged `*_best.pt` copies).
  `register_unity_catalog_model` attaches `supersedes_entry_id` and
  `source_sweep_*` governance tags when present and returns
  `'SKIPPED_NO_IMPROVEMENT'` when `require_improvement=True` and the candidate's
  held-out `test` `selection_metric` mean did not beat its `supersedes` entry.

---

## 4. Scope of Changes

* **`_constants`, `configs`, & `runtime`**: Added `SUPPORTED_STUDY_METRICS` and
  `'tuning_experiment'` in `_constants.py`, `BaseConfigSection.update_from_dict`
  and `RootConfig.from_dict`, linkage fields on `StudySweepConfig` and
  `StudyBaselineConfig`, Hydra defaults (`configs/hydra/study/default.yaml`),
  updated `configs/study_*.yaml` recipes, and unified schema validation over
  `BaseConfigSection.val` (`runtime.validator`) across `StudySweepConfig`,
  `StudyBaselineConfig`, `BaseConfigSection`, and `EvaluationConfig`.
* **`artifacts` & `session`**: Added `SweepPaths` (`artifacts/paths/sweep.py`),
  wired `ArtifactPaths.sweeps` and `catalog`/`sweeps` cross-fallbacks in
  `artifacts/paths/root.py`, and exported `compute_data_identity` and
  `strip_seed_from_config` on `landseg.session`.
* **`study`**: Evolved `BaselineCatalogEntry` to `v0.2.0` (with `v0.1.0` read
  compatibility), added `summarize_entry_validation` and `compare_entries` in
  `study.catalog`, added `resolve_sweep_anchor`, `apply_trial_params`,
  `SweepSummary` (`v0.1.0`), and direction-aware trial ranking in `study.sweep`
  / `study.analysis`, and wired `resolve_promoted_baseline_config` into
  `study.baseline.run_baseline`.
* **`execution` & `adapters`**: Persisted `SweepSummary` in
  `execute_study_sweep` and `execute_study_analysis`, registered `'study-sweep'`
  and conditional `baseline_anchor` / `sweep_source` preflight probes, and added
  anchor/promotion fluent setters on `StudySweepConfigurator` and
  `StudyBaselineConfigurator`.
* **`mlops`**: Migrated `sync_optuna_study` and `load_study_trials` onto
  `SweepPaths` and `SweepSummary`, removed orphan `{study_name}_best.pt` copies,
  and added sweep lineage tags plus `require_improvement` gating in
  `register_unity_catalog_model`.
* **`notebooks` & `docs`**: Updated `notebooks/03_study_sweep.ipynb` and
  `notebooks/03_study_baseline.ipynb` for the three-stage baseline $\rightarrow$
  anchored sweep $\rightarrow$ promoted baseline workflow, and synchronized
  `docs/ARCHITECTURE.md` plus EN/FR directory layout, project structure,
  workflow chart, and notebook guides.

---

## 5. Consequences

### Positive
* Every hyperparameter sweep can be anchored to a multi-seed catalog entry on
  identical prepared data, evaluated against cross-seed validation noise during
  search, and confirmed across multiple seeds on held-out `test` before entering
  `BaselineCatalog` or Unity Catalog.
* Inheriting controlled model, data-specification, dataloader, and engine
  sections from the anchor baseline prevents unintended drift in un-swept
  parameters while explicitly flagging proxy-schedule differences
  (`schedule_matched`).
* Persisting `base_config` and trial `params` inside `sweep_summary/v0.1.0`
  under `ArtifactPaths.sweeps` decouples downstream promotion tasks on
  Databricks from ephemeral `/tmp/optuna.db` driver storage.
* Eliminating ad-hoc `analysis/` JSON paths and uncataloged `*_best.pt` copies
  aligns `study-sweep`, `study-analysis`, and `mlops.storage` with ADR-0063 and
  ADR-0070.

### Trade-offs & Neutral Notes
* Promoting a sweep candidate executes $N$ confirmation training seeds plus $N$
  held-out `test` evaluations rather than reusing the single proxy-budget trial
  checkpoint; this compute cost is intentional to guard against validation
  selection bias.
* Deterministic `FixedTrial` replay requires sweep presets to remain pure
  functions of `(mutator, trial)` as established in
  [ADR-0044](ADR-0044-sweep-objective-presets.md).
* Existing `baseline_catalog_entry/v0.1.0` files remain readable via
  `RunRecord` fallback when resolving an anchor configuration.

---

## 6. Alternatives Considered

* **Insert the winning Optuna trial directly into `BaselineCatalog`**: Rejected
  because a single-seed, often reduced-epoch validation trial lacks cross-seed
  variance estimates, suffers from multi-trial selection bias, and has no
  held-out `test` evaluation, violating ADR-0071 Invariants 5 and 6.
* **Introduce a separate `study-promote` CLI command and configurator**: Rejected
  because candidate promotion shares the exact multi-seed execution, collision
  resumption, `test` evaluation, representative selection, and catalog append
  lifecycle of `study-baseline`; modeling promotion via `source_sweep_study` on
  `study-baseline` avoids command and notebook duplication.
* **Automatically `enqueue_trial` baseline parameters into Optuna**: Deferred as
  a default behavior because reverse-mapping arbitrary `RootConfig` trees onto
  18 presets (including conditional architectural parameters and user-narrowed
  search bounds) is brittle and misleading when sweep trials use a shorter proxy
  epoch budget than the baseline (`schedule_matched=False`).
* **Reconstruct promoted trial configs solely from `results/run_XXXX/run_record.json`**:
  Rejected as the sole mechanism because trial run folders may reside on scratch
  storage or be cleaned up independently of `artifacts/sweeps/`; replaying
  `FixedTrial(params)` onto `SweepSummary.base_config` keeps `sweep_summary.json`
  self-contained across decoupled cloud volumes.
