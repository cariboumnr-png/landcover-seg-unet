# ADR-0071: Reproducible Baseline Studies and Model Catalog

**Status:** Accepted — Implemented<br>
**Date:** 2026-11-27<br>
**Target release:** v0.7.0<br>
**Related:**
[ADR-0026](ADR-0026-study-layer-sweep-orchestration.md),
[ADR-0052](ADR-0052-replay-buffer-continual-learning.md),
[ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md),
[ADR-0067](ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md),
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md)<br>

---

## 1. Context & Problem Statement

Prior to this ADR, `landseg` could ingest, prepare, train, evaluate, sweep, and
register models on local and Databricks compute, and
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md)
established a canonical final checkpoint per run. However, the framework could
not yet produce a **reproducible baseline**: a multi-seed reference result that
could be repeated, compared against later framework or architecture changes,
reloaded in isolation, and traced back to the exact data, code, configuration,
and compute environment that produced it.

Six structural gaps prevented reliable baseline establishment:

### 1.1. Unseeded Training & Data Loading
* The only training-adjacent seed in configuration was `study.sweep.seed`, which
  seeded Optuna's `TPESampler` in `study/sweep/optimize.py`.
* Nothing under `session`, `runtime`, `execution`, or `SessionConfig` seeded
  Python, NumPy, PyTorch, `DataLoader` shuffle generators, or worker processes,
  and `MultiBlockDataset.__getitem__` ignored flip augmentation configuration.
* Identical configurations therefore could not reproduce weights or metrics, and
  seed-to-seed variance could not be measured deliberately.

### 1.2. Missing Run-Level Provenance
* `SessionPaths` declared checkpoints, logs, plots, previews,
  `checkpoints/status.json`, `evaluation.json`, and `step_results.json`, but no
  artifact inside a run folder recorded the resolved configuration fingerprint,
  `landseg` version, git commit and dirty-tree state, prepared-data digests,
  seed, hardware/runtime environment, or tracker run ID.
* Provenance depended on external MLflow or notebook state outliving the run
  folder, which ADR-0067's relocatable experiment roots did not guarantee.

### 1.3. Disagreement Between Study Ranking and Checkpoint Selection
* `study.sweep.make_objective` returned the validation metric of the **last**
  epoch reported by a trial, whereas `CheckpointCatalog.final` selected the
  **best** checkpoint of the final phase (`last_phase_best`).
* Trials could therefore be ranked by one model state and represented on disk by
  another.

### 1.4. Untruthful Run and Trial Terminal Statuses
* In `execution/workflows/study_sweep.py::_build_runner`, the `finally` block
  unconditionally set `SUCCESS` even after an exception or trial pruning.
* Session runners (`continuous.py`, `curriculum.py`) closed trackers in
  `finally` without passing an explicit outcome, causing `KeyboardInterrupt` and
  pruned generator exits (`GeneratorExit`) to finalize MLflow runs as
  `FINISHED`.

### 1.5. Non-Reloadable, Unlinked Model Registration & Unloaded Evaluation
* `mlops.registry.register_unity_catalog_model` logged raw `.pt` files without
  an `MLmodel` wrapper or signature, opened a detached registration run when no
  run was active, and probed legacy manifest paths (`_probe_manifest_hash`) that
  did not match the ADR-0067 prepared-data layout.
* `execution/pipelines/model_evaluate.py` built a fresh model without loading
  `eval_config.checkpoint` weights before running evaluation.

### 1.6. Absence of a Baseline & Model Catalog Concept
* `study_analysis` summarized top Optuna trials within a single search space,
  but no workflow repeated a fixed specification across seeds, evaluated final
  checkpoints strictly on the held-out `test` split, summarized cross-seed
  variance, or preserved an immutable comparison history.

---

## 2. Decision & Governing Invariants

This ADR introduces a **reproducible baseline study** workflow (`study-baseline`)
and an **append-only model catalog** (`BaselineCatalog`), while hardening run
provenance, deterministic seeding, study objective alignment, evaluation, and
Unity Catalog model publication. Hyperparameter sweeps remain available as a
downstream step, but baselines are established from fixed multi-seed specs.

Subsystem ownership follows
[ADR-0069](ADR-0069-first-class-module-boundary-hardening-and-subsystem-streamlining.md)
and
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md):

| Subsystem | Responsibility |
| :--- | :--- |
| `runtime` | Deterministic RNG seeding, DataLoader worker seeding, environment and git probes |
| `artifacts` | Schema-owned file and directory names for run records and baseline catalogs; run collision lookup |
| `session` | Writing and finalizing `run_record.json` during training; canonical checkpoint selection |
| `study` | Baseline specs, multi-seed execution and resumption, aggregation, append-only catalog entries |
| `mlops` | Publishing a catalog entry's representative run to MLflow / Unity Catalog as a `pyfunc` model |

### Invariant 1: Every Training Run Writes an Immutable-Identity Run Record
Each training run folder holds `run_record.json` (`run_record/v0.1.0`), written
when the run starts and finalized when it terminates. Identity fields (resolved
configuration, full and seed-excluded config fingerprints, `landseg` version,
git commit and dirty flag, prepared-splits and prepared-schema SHA-256 digests,
seed, determinism flag, and compute environment) are written once and never
mutated; finalization populates only terminal status, duration, run-relative
final checkpoint path, selection metric name/value, and tracker run ID.

### Invariant 2: Seeds Are Explicit and Recorded
`session.seed` is required as a non-negative integer for training sessions and
seeds Python, NumPy, PyTorch, the `DataLoader` shuffle generator, and worker
initialization through `runtime`. Optional `session.deterministic` enables
deterministic PyTorch/cuDNN algorithms and is recorded in `run_record.json`.

### Invariant 3: The Study Optimizes What the Catalog Keeps
The sweep objective returns the selection metric recorded on
`CheckpointCatalog.from_run(run).final` rather than the last epoch's step metric,
while keeping intermediate epoch reporting for Optuna pruning unchanged.

### Invariant 4: Terminal Status Is Truthful Everywhere
Every training run terminates in exactly one of `COMPLETED`, `PRUNED`, `FAILED`,
or `INTERRUPTED`, propagated consistently across `run_record.json`, session
reports, `step_results.json`, and MLflow run tags/statuses.

### Invariant 5: A Baseline Is a Fixed Spec Evaluated Strictly on `test`
A baseline specification defines a fixed configuration, an explicit list of
seeds, validation selection and test evaluation metrics, a representative
selection policy, and a comparison class. Executing it trains one run per seed
and evaluates each run's final checkpoint strictly on the `test` split. Test
metrics are never exposed to checkpoint or representative-run selection.

### Invariant 6: The Model Catalog Is Append-Only
Each `BaselineCatalog` entry records per-seed run summaries, cross-seed metric
means and standard deviations, the validation-selected representative run, spec
and seedless-config fingerprints, data identity, and framework provenance.
Entries are never overwritten; newer baselines may reference prior entries via
`supersedes` and declare their `comparison_class` (`data_baseline`,
`framework_regression`, or `architecture_experiment`). Only `COMPLETED` runs
sharing identical seed-excluded config fingerprints and data identities can be
grouped.

### Invariant 7: Publication Consumes the Catalog
`mlops` publishes a catalog entry by ID rather than probing run folders for
checkpoints. It packages the representative checkpoint and architecture metadata
as an MLflow `pyfunc` model logged directly inside the representative training
run, preserving lineage and attaching run-record, catalog-entry, and
data-identity fingerprints as model version tags.

---

## 3. Implemented Design

### 3.1. Deterministic Seeding & Run Records (`runtime`, `artifacts`, `session`)
* **Seeding primitives (`runtime.seeding`)**: `seed_everything(seed, deterministic=False)`
  seeds `random`, `numpy.random`, CPU/CUDA PyTorch generators, cuDNN flags, and
  `CUBLAS_WORKSPACE_CONFIG` when deterministic mode is enabled.
  `make_dataloader_generator` and picklable `make_worker_init_fn` seed
  `DataLoader` shuffling and worker processes, and `MultiBlockDataset` applies
  seeded flip augmentations consistently.
* **Environment & git probes (`runtime.hardware`, `runtime.platform`)**:
  `collect_environment_info` snapshots Databricks runtime, cluster ID, device,
  PyTorch/CUDA versions, and resolved AMP dtype. `is_git_dirty` inspects
  `git status --porcelain` while ignoring `*.ipynb`, `.ipynb_checkpoints`, and
  `notebooks/` mutations so interactive notebook execution across environments
  does not falsely flag code changes (returning `None` outside git worktrees).
* **Run record (`session.orchestration.run_record`)**: `SessionPaths.run_record`
  declares `run_record.json`. `RunRecord.start` writes the ADR-0063 envelope at
  session start, and `RunRecord.finalize` reloads and updates only terminal
  outcome fields inside `BaseRunner` `finally` blocks.

### 3.2. Objective Alignment & Truthful Status (`session`, `study.sweep`, `execution`)
* **Canonical checkpoint metric**: `CheckpointCatalog` exposes `final_entry` and
  `final_metric` under the `last_phase_best` policy. `study.sweep.make_objective`
  synchronizes `study.sweep.selection_metric` with session monitoring, records it
  in Optuna `trial.user_attrs`, and returns `CheckpointCatalog.from_run(run).final_metric`.
* **Explicit outcome propagation**: `ContinuousRunner`, `CurriculumRunner`,
  `ModelTraining`, and `study_sweep._build_runner` explicitly classify normal
  completion (`COMPLETED`), `GeneratorExit` / `optuna.TrialPruned` (`PRUNED`),
  `KeyboardInterrupt` (`INTERRUPTED`), and runtime exceptions (`FAILED`).
* **Unified step & tracker records**: `step_results.json` uses a structured
  `step_results/v0.1.0` envelope carrying `status` and `steps`. `MLFlowTracker`
  supports nested child runs when an outer run is active, guards `close(status)`
  idempotently, records a `terminal_status` tag, and maps statuses onto MLflow's
  terminal states (`FINISHED`, `FAILED`, `KILLED`).

### 3.3. Baseline Study & Model Catalog (`study.baseline`, `study.catalog`, `execution`)
* **Schema & entry surfaces**: `StudyBaselineConfig` (`configs/schema/study/baseline.py`),
  `configs/study_baseline.yaml`, the `study-baseline` CLI/executor target,
  preflight suite registration, and `StudyBaselineConfigurator` define and
  validate multi-seed baseline studies (`continuous` or `curriculum` mode).
* **Checkpoint-loaded evaluation**: `ModelEvaluation` loads
  `session.evaluation.checkpoint` via `artifacts.load_checkpoint` before running
  inference and writes `target_metrics` and `mtl_metrics` (`iou`, `gem`) to
  `evaluation.json`.
* **Idempotent execution & resumption (`study.run_baseline`)**: Computes the
  baseline `spec_fingerprint` and `data_identity`, returns the existing
  `BaselineCatalogEntry` when all seeds are already complete, and reuses
  individual `COMPLETED` seed runs via `artifacts.find_run_collision` when
  resuming an interrupted study. Clean-tree enforcement defaults to
  `allow_dirty: false` for headless/CLI execution while
  `notebooks/03_study_baseline.ipynb` defaults `allow_dirty=True` for
  interactive sessions.
* **Append-only catalog (`study.BaselineCatalog`, `artifacts.CatalogPaths`)**:
  Persists immutable `baseline_catalog_entry/v0.1.0` envelopes under
  `<exp_root>/artifacts/catalog/entries/<entry_id>.json` and maintains a
  rebuildable `index.json` (`baseline_catalog_index/v0.1.0`). Representative run
  selection (`median_seed` or `best_seed`, honoring metric optimization
  direction with lowest-seed tie-breaking) operates strictly on validation
  metrics.

### 3.4. Catalog-Driven Publication (`mlops`)
* **`LandsegPyfuncModel` (`mlops.pyfunc`)**: Bundles the representative
  checkpoint alongside self-contained architecture/head/domain metadata
  (`pyfunc_model_meta/v0.1.0`), an explicit `ModelSignature`, and a synthetic
  patch input example so `mlflow.pyfunc.load_model` reconstructs `MultiHeadUNet`
  and runs deterministic inference in a fresh process without dataset files.
* **Lineage-preserving registration (`mlops.registry`)**:
  `register_unity_catalog_model` accepts `entry_id` and `catalog_dpath`,
  resolves the representative run and `RunRecord`, removes `_probe_manifest_hash`
  in favor of `RunRecord` data-identity digests, resumes `tracker_run_id`
  (supporting nested MLflow runs), logs the `pyfunc` artifact, and registers a
  Unity Catalog / MLflow `ModelVersion` tagged with `run_record_fingerprint` and
  `catalog_entry_fingerprint`.

---

## 4. Scope of Changes

* **`runtime`**: Added `seeding.py` (`seed_everything`,
  `make_dataloader_generator`, `make_worker_init_fn`), `collect_environment_info`
  in `hardware.py`, and notebook-ignoring `is_git_dirty` in `platform.py`.
* **`configs` & `_constants`**: Added `seed` and `deterministic` to
  `SessionConfig`, `selection_metric` to `StudySweepConfig`,
  `StudyBaselineConfig` (`configs/schema/study/baseline.py`),
  `configs/study_baseline.yaml`, and `study-baseline` command registration.
* **`artifacts`**: Added `SessionPaths.run_record`, `CatalogPaths`
  (`artifacts/paths/catalog.py`) wired on `ArtifactPaths.catalog`, and
  `RunRecord`-backed session collision scanning in `find_run_collision`.
* **`session`**: Added `RunRecord` (`session/orchestration/run_record.py`),
  `CheckpointCatalog.final_entry` / `final_metric`, seeded `DataLoader` and
  `MultiBlockDataset` flip handling, `step_results/v0.1.0` envelopes, explicit
  terminal status handling in runners, and nested/idempotent `MLFlowTracker`
  closing.
* **`study`**: Aligned `study.sweep.make_objective` with
  `CheckpointCatalog.final_metric`, and added `study.catalog` (`BaselineCatalog`,
  `BaselineCatalogEntry`) and `study.baseline` (`run_baseline`) with strict
  isolation from `landseg.mlops`.
* **`execution` & `adapters`**: Loaded checkpoints and persisted `iou`/`gem`
  summaries in `ModelEvaluation`, hardened terminal status handling in
  `ModelTraining` and `study_sweep`, added `execute_study_baseline`, preflight
  checks, `BaseConfigurator.set_seed`, and `StudyBaselineConfigurator`.
* **`mlops`**: Added `LandsegPyfuncModel` (`mlops/pyfunc.py`) and refactored
  `register_unity_catalog_model` (`mlops/registry.py`) to publish catalog
  entries from representative training runs.
* **`notebooks` & `docs`**: Added `notebooks/03_study_baseline.ipynb` (ordered
  ahead of `03_study_sweep.ipynb`), updated `02_model_train.ipynb` and
  `03_study_sweep.ipynb` for explicit seeding and `RunRecord` inspection, and
  synchronized EN/FR project structure, directory layout, and notebook guides.

---

## 5. Consequences

### Positive
* Every registered model traces back through its `BaselineCatalog` entry and
  `run_record.json` to exact prepared-data digests, code lineage, configuration,
  seed, and hardware environment without depending on transient notebook state.
* Framework, data, and architecture changes can be evaluated quantitatively
  against historical catalog entries (`data_baseline`, `framework_regression`,
  `architecture_experiment`) relative to measured cross-seed variance.
* Interrupted multi-seed baselines resume cleanly without retraining completed
  seeds, and published models reload standalone via `mlflow.pyfunc.load_model`.
* [ADR-0052](ADR-0052-replay-buffer-continual-learning.md) gains a governed
  catalog entry to serve as its Tier 1 base model and historical forgetting
  reference.

### Trade-offs & Neutral Notes
* Requiring `session.seed` on training configurations is an intentional schema
  contract change so unseeded training cannot happen silently.
* Multi-seed baselines multiply training compute proportionally to seed count
  (defaulting to three seeds).
* Full GPU determinism (`session.deterministic=True`) can reduce throughput on
  certain CUDA kernels, so it remains opt-in and explicitly recorded in every
  run record.
* Pre-v0.7.0 run folders without `run_record.json` remain readable via ADR-0070
  path handles but cannot be grouped into `BaselineCatalog` entries.

---

## 6. Alternatives Considered

* **Use Optuna studies as the model catalog**: Rejected because Optuna stores
  trial parameters and scalar values tied to a single search space rather than
  data identity, code lineage, or held-out `test` split evaluations.
* **Rely on MLflow alone as the primary source of truth**: Rejected because
  experiment roots must remain self-contained and relocatable offline
  ([ADR-0067](ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md));
  MLflow and Unity Catalog serve as the publication and governance layer.
* **Adopt an external lineage tool (e.g., DVC)**: Deferred to avoid introducing
  a second storage abstraction atop Unity Catalog Volumes when `run_record.json`
  and `BaselineCatalog` satisfy all provenance invariants directly.
* **Run hyperparameter sweeps prior to establishing a baseline**: Rejected
  methodologically because sweep rankings cannot be distinguished from random
  initialization and data-order noise without seeded multi-run baselines;
  `03_study_baseline.ipynb` accordingly precedes `03_study_sweep.ipynb`.
