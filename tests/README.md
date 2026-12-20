# Landseg Test Suite Reference

[English](README.md) | [Français](README_fr.md)

The test suite enforces `docs/ARCHITECTURE.md` boundaries and [ADR-0073](../docs/ADRs/ADR-0073-boundary-contract-test-system-overhaul.md) public-surface contracts across architectural guards, isolated unit suites, and synthetic end-to-end integration pipelines.

---

## Quick-Run Commands

```powershell
# 1. Static architecture, dependency-tier, header, and test-boundary guards (~5s)
.\.venv\Scripts\pytest tests/unit/test_00_guards.py -m architecture -q

# 2. Full unit suite (24 suites, including slow PEP 562 lazy-import probe)
.\.venv\Scripts\pytest tests/unit -q

# 3. Targeted subsystem / suite execution during active work
.\.venv\Scripts\pytest tests/unit/geopipe -q

# 4. Integration suite (9 real synthetic raster & multi-stage workflow suites)
.\.venv\Scripts\pytest tests/integration -q

# 5. Lint and static type checks (10.00/10 tests & scripts, >= 9.90 src, 0 pyright errors)
.\.venv\Scripts\pylint tests scripts
.\.venv\Scripts\pylint -j 0 --fail-under=9.9 --fail-on=E src/landseg
.\.venv\Scripts\python -m pyright --pythonpath .\.venv\Scripts\python.exe src tests scripts
```

---

## Test Layers & Suite Reference

### Architectural Guards (`architecture` + `unit`)

| Suite | Target | Verified Behaviour & Key Invariants |
| :--- | :--- | :--- |
| [test_00_guards.py](unit/test_00_guards.py) | Repo-wide `src/`, `scripts/`, `notebooks/`, & `tests/` | Validates package dependency tiers, forbidden third-party imports, 2-segment facade imports across all notebooks and `scripts/`, PEP 562 lazy `__init__.py` exports (`slow` unit probe), 20-line Crown headers, `np`/`pd` alias ban, GWT docstrings, `< 1,000`-line ceiling, zero `protected-access` / `._` lookups, and test/fixture import boundaries. |

### Top-Level Boundary Unit Suites (`tests/unit/test_*.py`)

Each top-level unit suite imports strictly 2-segment `landseg.<pkg>` or `landseg.adapters.{api,cli}` public facades.

| Suite | Package Boundary | Verified Behaviour & Key Invariants |
| :--- | :--- | :--- |
| [test_core.py](unit/test_core.py) | `landseg.core` | Validates `DataSpecs` contracts, training/validation/inference step containers, target metric resolution, and protocol shapes. |
| [test_configs.py](unit/test_configs.py) | `landseg.configs` | Verifies structured `RootConfig` composition, Hydra defaults, and `ConfigValidationError` failure paths. |
| [test_runtime.py](unit/test_runtime.py) | `landseg.runtime` | Checks CPU/CUDA device resolution, deterministic seeding, `ParallelExecutor`, loggers, validators, and host/git probes. |
| [test_artifacts.py](unit/test_artifacts.py) | `landseg.artifacts` | Verifies path handles (`ArtifactPaths`, `SessionPaths`, etc.), lifecycle policies, JSON/NPZ envelopes, fingerprinting, collision lookup, and checkpoint I/O. |
| [test_knowledge.py](unit/test_knowledge.py) | `landseg.knowledge` | Validates taxonomy/class-count resolution, similarity matrices, and SentenceTransformer embedding persistence. |
| [test_inference.py](unit/test_inference.py) | `landseg.inference` | Tests spatial blend kernels, strip-bounded `TiledInferenceEngine`, `TiledInferencer` streaming runner, `build_inferencer`, batch invariance, and cleanup guards. |
| [test_mlops.py](unit/test_mlops.py) | `landseg.mlops` | Tests `model_meta` construction, MLflow PyFunc signature & roundtrip inference parity, Databricks/local URI helpers, Optuna sync, and gated catalog registration. |
| [test_study.py](unit/test_study.py) | `landseg.study` | Verifies append-only `BaselineCatalog` append/resume/comparison, anchored Optuna sweeps, trial ranking, and candidate promotion. |
| [test_visual.py](unit/test_visual.py) | `landseg.visual` | Tests headless palette colorization, training curves, prediction previews, confusion matrices, per-class bars, and spatial/spectral plots. |
| [test_adapters.py](unit/test_adapters.py) | `landseg.adapters` | Tests fluent configurators, decoupled vs. experiment-root path wiring, programmatic API facades, and Hydra CLI resolution. |

### Grouped Execution Boundary Unit Suites (`tests/unit/execution/`)

Grouped by command domain and dependency weight while still importing strictly 2-segment `landseg.execution` public facades.

| Suite | Package Boundary | Verified Behaviour & Key Invariants |
| :--- | :--- | :--- |
| [test_preflight_etl.py](unit/execution/test_preflight_etl.py) | `landseg.execution` | Verifies command dispatch, preflight evaluation, and atomic/batch ETL pipeline stages (`world-grid`, `data-harmonize`, `data-ingest`, `data-prepare`). |
| [test_model_session.py](unit/execution/test_model_session.py) | `landseg.execution` | Verifies `model-train`, `model-evaluate`, and `diagnose-overfit` validation, seeding order, checkpoint loading, and terminal report persistence. |
| [test_study_workflows.py](unit/execution/test_study_workflows.py) | `landseg.execution` | Verifies `study-analysis`, `study-baseline` (promotion), and `study-sweep` orchestration plus truthful terminal status sync across sinks. |

### Subsystem Boundary Unit Suites (`tests/unit/{geopipe,models,session}/`)

Subsystem suites may import their own package's public `__init__.py` sub-facades in addition to 2-segment cross-package facades.

| Suite | Subsystem | Verified Behaviour & Key Invariants |
| :--- | :--- | :--- |
| [test_contracts_core.py](unit/geopipe/test_contracts_core.py) | `landseg.geopipe` | Tests `GridLayout`, `DataBlock`, `DataCatalog`, `DomainTileMap`, `DataSpec` lineage, stage validators, and domain loggers. |
| [test_rasters.py](unit/geopipe/test_rasters.py) | `geopipe.rasters` | Verifies CRS/resolution checks, overlap/reprojection bounds, windowed reads with padding/edge modes, VRT mosaics, stacking, masks, tags, and warping. |
| [test_grid_harmonize.py](unit/geopipe/test_grid_harmonize.py) | `geopipe.{grid,harmonize}` | Tests world-grid build/cache lifecycle, `DatasetManifestBuilder` compilation, and manifest entry normalization. |
| [test_ingest.py](unit/geopipe/test_ingest.py) | `geopipe.ingest` | Validates ingestion contexts, raster-to-grid mapping, block assembly, spectral/topo derivations, collision policies (`skip`/`overwrite`/`error`), and domain maps. |
| [test_prepare.py](unit/geopipe/test_prepare.py) | `geopipe.prepare` | Verifies dataset view filtering, spatial partitioning, block materialization/stats, stage handlers, and overfit dataspec creation. |
| [test_core.py](unit/models/test_core.py) | `models.core` | Tests `HeadManager` activation/freezing, `FiLM`/`Concat` conditioning adapters, `DomainContextRouter`, and numeric safety clamping. |
| [test_backbones.py](unit/models/test_backbones.py) | `models.backbones` | Verifies `unet`, `unetpp`, and `unetppp` backbones across `conv`, `hybrid`, and `transformer` bottlenecks. |
| [test_frames_factory.py](unit/models/test_frames_factory.py) | `landseg.models` | Tests `MultiHeadUNet` assembly, logit adjustment scaling, forward/backward gradient finiteness, and `state_dict` roundtrip parity. |
| [test_contracts_data.py](unit/session/test_contracts_data.py) | `session.data` | Verifies `MultiBlockDataset`, collate functions, memory caching tiers, and deterministic dataloader seeding/workers. |
| [test_engine.py](unit/session/test_engine.py) | `session.engine` | Tests loss primitives, MTL constraints, consistency regularizers, confusion/GEM metrics, optimization/schedulers, `BatchEngine`, trainer/evaluator, and `EpochRunner`. |
| [test_orchestration.py](unit/session/test_orchestration.py) | `session.orchestration` | Tests `CallbackDispatcher`, `CheckpointCatalog`, `RunRecord`, `ContinuousRunner`, `CurriculumRunner`, preview inference/gating, and `build_session_runner`. |

### Integration Suites (`tests/integration/test_*.py`)

All integration suites execute against isolated `tmp_path` workspaces using canonical synthetic GeoTIFF inputs (`dummy_data_paths`) and in-process `ParallelExecutor`.

| Suite | Workflow / Lifecycle | Verified Behaviour & Key Invariants |
| :--- | :--- | :--- |
| [test_preflight_blocking.py](integration/test_preflight_blocking.py) | Preflight readiness | Confirms downstream commands block (`BLOCKED`) until upstream ETL artifacts exist, flip to `READY` sequentially, enforce strict mode, and persist JSON reports. |
| [test_batch_ingest.py](integration/test_batch_ingest.py) | Batch ETL & collisions | Validates multi-batch catch-up ingestion, targeted `harmonization_run` selection, spectral/topo derivation, and harmonization collision skipping. |
| [test_e2e_intake.py](integration/test_e2e_intake.py) | `world-grid` -> `e2e-intake` | Verifies continuous intake builds harmonized VRT masks and canonical block catalog/schema on disk. |
| [test_diagnose_overfit.py](integration/test_diagnose_overfit.py) | `diagnose-overfit` | Verifies single square diagnostic block creation, bounded CPU overfit epochs, `overfit_summary.json` persistence, and cached block reuse. |
| [test_e2e_experiment.py](integration/test_e2e_experiment.py) | `e2e-experiment` + `model-evaluate` | Executes full ETL + CPU UNet training + `RunRecord`/`CheckpointCatalog` validation followed by checkpoint evaluation. |
| [test_reproducibility.py](integration/test_reproducibility.py) | Seeded CPU determinism | Proves identical seeds produce identical `step_results.json` trajectories while distinct seeds diverge (ADR-0071 AC-2). |
| [test_study_baseline.py](integration/test_study_baseline.py) | `study-baseline` lifecycle | Exercises 3-seed baseline training/test evaluation, catalog aggregation, idempotent rerun reuse, and partial-seed crash recovery (AC-5/AC-6). |
| [test_anchored_sweep_promotion.py](integration/test_anchored_sweep_promotion.py) | `study-sweep` promotion | Verifies baseline-anchored Optuna sweep, `FixedTrial` promotion to baseline, and improvement-gated registry publication (ADR-0072). |
| [test_mlops_publication.py](integration/test_mlops_publication.py) | MLflow PyFunc serving | Validates SQLite MLflow registry lineage/fingerprints and fresh-subprocess PyFunc inference parity with `prepared_data` hidden (AC-9). |

---

## Shared Fixtures & Builders Map

| Module | Key Exports / Fixtures | Purpose |
| :--- | :--- | :--- |
| [conftest.py](conftest.py) | `tmp_artifact_root`, `deterministic_seed`, `dummy_data_paths`, `dummy_geotiff_factory` | Auto-applies pytest layer markers (`architecture`, `unit`, `integration`) and provides root session fixtures. |
| [fixtures/configs.py](fixtures/configs.py) | `make_root_config`, `make_unet_backbone_config`, `make_domain_target_config` | Builds isolated minimal `RootConfig`, UNet, and conditioner schemas lazily. |
| [fixtures/data.py](fixtures/data.py) | `make_in_memory_dataspecs`, `make_disk_dataspecs` | Generates synthetic in-memory and `.npz`-backed `DataSpecs`. |
| [fixtures/models.py](fixtures/models.py) | `make_fake_multihead_model` | Returns lightweight `MultiheadModelLike` stub for fast engine/execution tests. |
| [fixtures/rasters.py](fixtures/rasters.py) | `make_geotiff_factory`, `ensure_session_dummy_data` | Writes synthetic multi-band GeoTIFFs and session-scoped canonical dummy raster datasets. |
| [unit/conftest.py](unit/conftest.py) | `in_memory_dataspecs`, `micro_dataspecs`, `dataspecs`, `micro_disk_dataspecs`, `mock_model`, `runtime_env_stubber`, `dummy_checkpoint_recorder` | Lazy unit-wide dataspec, model, runtime-stub, and checkpoint helpers. |
| [unit/session/conftest.py](unit/session/conftest.py) | `session_config`, `mock_session_paths`, `mock_dataloaders`, `mock_engine_tasks`, `mock_runtime`, `mock_dispatcher`, `mock_evaluator`, `mock_trainer` | Shared session engine and orchestration fixtures. |
| [integration/conftest.py](integration/conftest.py) | `synchronous_parallel_executor`, `etl_config_factory`, `prepared_dummy_dataset`, `cpu_baseline_config_factory` | Forces in-process `ParallelExecutor` execution and builds isolated ETL/baseline workflows. |

---

## Authoring Guardrails

* **Follow engineering conventions**: Adhere to Crown Copyright headers, 3-category imports, One-or-Vertical wrapping with local sibling symmetry, and `Given: / When: / Then:` test docstrings in [repo_conventions.md](../docs/repo_conventions.md).
* **Respect boundary walls**: Never use `protected-access` pragmas or private `._` attribute lookups in tests; add shared fixtures to the lowest appropriate `conftest.py` (never inside `test_*.py`).
* **Keep suites modular**: Keep every test file strictly under 1,000 lines and run `pylint`, `pyright`, and targeted `pytest` suites before committing.
