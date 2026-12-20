# Architecture Overview

**Last updated: 2026-12-19**

`landseg` is a modular geospatial semantic segmentation platform for multi-spectral and multi-task land-cover mapping. The system separates spatial data engineering, neural architecture assembly, training/evaluation execution, experiment artifact lifecycle, and user-facing entry points into strictly bounded first-class packages.

---

## Table of Contents

- [1. Architectural Overview](#1-architectural-overview)
- [2. System Layers and Dependency Rules](#2-system-layers-and-dependency-rules)
- [3. End-to-End Pipeline and Workflow Lifecycle](#3-end-to-end-pipeline-and-workflow-lifecycle)
- [4. First-Class Module Contracts](#4-first-class-module-contracts)
  - [4.1 `core`: Shared Vocabulary and Cross-Module Contracts](#41-core-shared-vocabulary-and-cross-module-contracts)
  - [4.2 `configs`: Configuration Composition and Schema Validation](#42-configs-configuration-composition-and-schema-validation)
  - [4.3 `runtime`: Execution Environment, Determinism, and Guardrails](#43-runtime-execution-environment-determinism-and-guardrails)
  - [4.4 `artifacts`: Storage Topology, Path Handles, and Experiment Ledger](#44-artifacts-storage-topology-path-handles-and-experiment-ledger)
  - [4.5 `knowledge`: Domain Taxonomy and Ecological Priors](#45-knowledge-domain-taxonomy-and-ecological-priors)
  - [4.6 `geopipe`: Geospatial ETL and Dataset Preparation Engine](#46-geopipe-geospatial-etl-and-dataset-preparation-engine)
  - [4.7 `models`: Modular Segmentation Architecture Engine](#47-models-modular-segmentation-architecture-engine)
  - [4.8 `session`: Training, Evaluation, and State Execution Engine](#48-session-training-evaluation-and-state-execution-engine)
  - [4.9 `inference`: Strip-Bounded Tiled Production Inference Engine](#49-inference-strip-bounded-tiled-production-inference-engine)
  - [4.10 `mlops`: Model Packaging, Registry, and Inference Portability](#410-mlops-model-packaging-registry-and-inference-portability)
  - [4.11 `execution`: Preflight Gatekeeping, Pipelines, and Workflows](#411-execution-preflight-gatekeeping-pipelines-and-workflows)
  - [4.12 `adapters`: Programmatic Python API and CLI Translation Layer](#412-adapters-programmatic-python-api-and-cli-translation-layer)
  - [4.13 `study`: Baseline Studies, Catalogs, and Hyperparameter Sweeps](#413-study-baseline-studies-catalogs-and-hyperparameter-sweeps)
  - [4.14 `visual`: Headless Diagnostic Plotting and Colorization](#414-visual-headless-diagnostic-plotting-and-colorization)
- [5. Cross-Cutting System Invariants](#5-cross-cutting-system-invariants)
- [6. Verification Strategy and TDD Contract](#6-verification-strategy-and-tdd-contract)
- [7. Key Architecture Decision Records (ADRs)](#7-key-architecture-decision-records-adrs)

---

## 1. Architectural Overview

`landseg` is governed by four structural principles:

1. **Boundary-First Modularity (`ADR-0011`, `ADR-0069`):** Top-level packages under `src/landseg/` communicate exclusively through public `__init__.py` surfaces, typed configuration schemas (`configs`), and shared protocols/DTOs (`core`). Internal submodules (`builder.py`, `lifecycle.py`, `calc.py`) are private implementation details.
2. **ETL-First Geospatial Pipeline (`ADR-0054`, `ADR-0056`, `ADR-0057`):** Raw geospatial rasters are transformed through discrete, idempotent, grid-keyed stages (`world_grid` -> `data_harmonize` -> `data_ingest` -> `data_prepare`) before any model sees a tensor.
3. **Decoupled Artifact & Lineage Management (`ADR-0014`, `ADR-0063`, `ADR-0067`):** Stages never hardcode filesystem layouts. All paths, single-file artifact envelopes, scratch staging, checkpoints, and provenance records are mediated by `artifacts`.
4. **Fail-Fast Control Plane (`ADR-0060`, `ADR-0064`):** `execution` validates contracts, upstream lineage, hardware readiness, and retention policies via `PreflightEngine` prior to running any pipeline or multi-stage study workflow.

---

## 2. System Layers and Dependency Rules

Packages are organized into five strict dependency tiers. Dependencies flow **downward only**; peer packages within the same tier must not import each other's internals.

```text
+-----------------------------------------------------------------------+
| Tier 5: Outer Adapters                                                |
|   adapters (api configurators, cli resolver)                          |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Tier 4: Studies, Control Plane & MLOps                                |
|   study (baseline/sweep)   execution (preflight/pipelines)   mlops    |
+-------------------+-------------------------------+-------------------+
                    |                               |
+-------------------v-------------------------------v-------------------+
| Tier 3: Domain & Compute Engines                                      |
|   geopipe (ETL)   models (arch)   session (loop)   inference (tiled)  |
+-------------------+-------------------------------+-------------------+
                    |                               |
+-------------------v-------------------------------v-------------------+
| Tier 2: Storage, Domain Priors & Visualization                        |
|   artifacts (paths/ledger)    knowledge (taxa)    visual (plotting)   |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| Tier 1: Contracts, Runtime & Configuration                            |
|   core (protocols/specs)    runtime (env/validator)   configs (hydra) |
+-----------------------------------------------------------------------+
```

*Test Support:* `landseg.testing` (`tiff`, `pre_harmonize`, `pre_mosaic`) provides synthetic geospatial generators backed by Tiers 1–2 and is never imported by production packages.

| Rule | Constraint |
| :--- | :--- |
| **No Upward Imports** | Lower tiers (`core`, `runtime`, `configs`, `artifacts`, `visual`) never import from `geopipe`, `models`, `session`, `inference`, `study`, `mlops`, `execution`, or `adapters`. |
| **Peer Engine Isolation** | `geopipe`, `models`, `session`, and `inference` do not import each other directly; they exchange contracts via `core` and `configs`. Likewise, `study` never imports `mlops` or `execution`, and `visual` never imports `artifacts`. |
| **Adapter Thinness** | `adapters` translates user intent into `configs` and dispatches to `execution`; it contains no domain computation or disk I/O. |
| **Public Surface Imports** | Cross-package imports target top-level package exports (`landseg.<pkg>`), never private `_...` modules or unexported leaf files. |

---

## 3. End-to-End Pipeline and Workflow Lifecycle

```text
  [User: CLI / Python API / Notebook]
                  │
                  ▼
       adapters (api / cli)
                  │  resolves overrides
                  ▼
       configs (RootConfig)
                  │  validated schema
                  ▼
   execution.PreflightEngine ────► [Fail-Fast Readiness Report]
                  │  all critical checks pass
                  ▼
        execution.Executor
         ├──► 1. geopipe.grid       ──► Canonical World Grid
         ├──► 2. geopipe.harmonize  ──► Aligned & Normalized Rasters
         ├──► 3. geopipe.ingest     ──► Grid-Keyed DataBlocks + Manifest
         ├──► 4. geopipe.prepare    ──► Partitioned & Materialized Dataset
         ├──► 5. models.ModelFactory + session (Train) ──► Checkpoints + Metrics
         ├──► 6. session (Evaluate) ──► Evaluation Report
         ├──► 7. mlops (Registry)   ──► Versioned PyFunc Model Bundle (v0.2.0)
         └──► 8. model-predict      ──► Georeferenced GeoTIFFs + prediction_record/v0.1.0
                  │
                  ▼
     artifacts (Ledger & Paths) ────► Single-File Envelopes & Lineage Log
```

Higher-level workflows in `execution/workflows/` compose these stages into standard operational patterns:
- **Intake & Diagnostics:** `e2e_intake`, `batch_ingest`, `diagnose_overfit`
- **Training & Experimentation:** `e2e_experiment`, `study_baseline`, `study_sweep`, `study_analysis`

---

## 4. First-Class Module Contracts

Each first-class package below is defined by its **public surface**, **responsibility**, **expected behavior** (the behavioral invariants frozen by unit tests), and **boundary wall**.

---

### 4.1 `core`: Shared Vocabulary and Cross-Module Contracts

- **Public Surface:** `landseg.core` (`data_specs`, `model_protocol`, `session_results`)
- **Responsibility:** Defines domain data specifications, structural model protocols, and structured execution result objects shared across all upper tiers.
- **Expected Behavior:**
  - Validates band definitions, label schemes, channel counts, and spatial shapes at instantiation, raising explicit errors on inconsistent dimensions or missing label mappings.
  - Enforces `ModelProtocol` structural conformance (forward input signature, multi-head output dictionary contract, and domain metadata exposure) without coupling consumers to concrete `torch.nn.Module` subclasses.
  - Captures training, validation, and evaluation metrics, loss histories, checkpoint handles, and terminal run states in immutable, serializable result structures.
- **Boundary Wall:** Pure types and protocols only. Performs zero disk I/O, zero PyTorch tensor execution, and zero YAML parsing.

---

### 4.2 `configs`: Configuration Composition and Schema Validation

- **Public Surface:** `landseg.configs` (`schema/*`, `hydra/*`)
- **Responsibility:** Composes modular Hydra defaults and user overrides into strictly typed, validated configuration trees for data, models, sessions, and studies.
- **Expected Behavior:**
  - Merges sub-schemas (`data`, `models`, `session`, `study`) into `RootConfig` with deterministic precedence over defaults.
  - Fails fast at parse/validation time on logically invalid settings (e.g., non-positive batch sizes, incompatible backbone/conditioner dimensions, invalid loss/metric task mappings, or malformed sweep objectives).
  - Supports lossless round-trip conversion between structured Python dataclasses and plain dictionaries/YAML.
- **Boundary Wall:** Validates internal configuration consistency only. Never probes the filesystem, checks GPU availability, or reads raster headers.

---

### 4.3 `runtime`: Execution Environment, Determinism, and Guardrails

- **Public Surface:** `landseg.runtime` (`hardware`, `platform`, `seeding`, `concurrency`, `validator`, `logger`, `interactive`)
- **Responsibility:** Isolates host hardware, OS/platform traits, concurrency limits, structured logging, and RNG state from domain logic.
- **Expected Behavior:**
  - Given an integer seed, initializes Python, NumPy, and PyTorch RNG states deterministically so repeated runs produce identical partitions, initial weights, and batch orders.
  - Accurately detects available compute devices (CPU/CUDA), safe DataLoader worker counts, and execution context (CLI vs. interactive notebook/Databricks), degrading gracefully under constrained resources.
  - Configures structured logging idempotently without duplicating handlers and validates host runtime prerequisites before compute begins.
- **Boundary Wall:** Knows about the host machine and Python process; knows nothing about geospatial schemas, model architectures, or experiment directory trees.

---

### 4.4 `artifacts`: Storage Topology, Path Handles, and Experiment Ledger

- **Public Surface:** `landseg.artifacts` (`paths/*`, `controller`, `ledger`, `checkpoint`, `policy`, `storage/*`)
- **Responsibility:** Governs canonical directory layouts, typed path resolution, atomic artifact persistence, checkpoint selection, and experiment provenance.
- **Expected Behavior:**
  - Resolves deterministic, typed path handles for every stage (`world_grid`, `data_harmonization`, `data_ingestion`, `data_preparation`, `session`, `predictions`, `knowledge`, `catalog`, `sweep`) across both primary and auxiliary experiment roots.
  - Writes stage outputs atomically via temporary scratch staging and single-file artifact envelopes (`npzio`, `scratch`), ensuring interrupted runs never leave partial artifacts marked complete.
  - Records stage lineage in the experiment ledger, enforces retention policies, and deterministically resolves best vs. final checkpoints for downstream evaluation or promotion.
- **Boundary Wall:** Manages storage locations, envelopes, and provenance metadata without interpreting raster pixel semantics or training metrics.

---

### 4.5 `knowledge`: Domain Taxonomy and Ecological Priors

- **Public Surface:** `landseg.knowledge` (`taxonomy`, `resolver`, `embeddings`)
- **Responsibility:** Translates ecological domain taxonomies and precomputed species trait embeddings into deterministic class mappings and similarity priors.
- **Expected Behavior:**
  - Maps raw species codes, grouped ecological profiles, and contiguous model class IDs bi-directionally and deterministically, failing explicitly on unknown or ambiguous codes.
  - Loads species embeddings and pairwise similarity matrices while verifying alignment with the active label scheme (matching class cardinality, index order, bounded symmetry, and metadata hash integrity).
- **Boundary Wall:** Read-only domain lookup and alignment service. Never modifies loss weights or mutates dataset rasters.

---

### 4.6 `geopipe`: Geospatial ETL and Dataset Preparation Engine

- **Public Surface:** `landseg.geopipe` (`contracts`, `core`, `rasters`, `grid`, `harmonize`, `ingest`, `prepare`, `stages`, `factory`, `validation`, `diagnostic`)
- **Responsibility:** Executes all spatial data engineering from raw multi-source rasters to normalized, partitioned, model-ready datasets.
- **Subsystems & Expected Behavior:**
  - **`contracts` & `core`:** Enforces stage input/output contracts, `GridLayout` tile coordinate math, `DataBlock` spatial/channel invariants, `DomainTileMap` indexing, and `PreparedSchema` definitions.
  - **`rasters`:** Provides pure spatial primitives (`geometry`, `mask`, `normalize`, `stack`, `tiling`, `warp`, `vrt`, `mosaic`, `writer`) preserving CRS, affine transforms, nodata masks, and pixel alignment, including shared `normalize_image_window`, `iter_tiled_windows`, and scratch-staged `TiledGeoTIFFWriter`.
  - **`grid` & `harmonize`:** Constructs canonical world grids (`grid`) and normalizes/composites multi-band source rasters onto aligned target extents (`harmonize`).
  - **`ingest`:** Maps harmonized rasters into domain-indexed `DataBlock` envelopes (`blocks`, `domains`) and handles incremental batch ingestion and block collision lifecycles (`ADR-0059`).
  - **`prepare`:** Applies spatial AOI partitioning, filtering, hydration, scoring, and stratification (`partition`), computes dataset statistics, and materializes views/tensors (`materialize`, `dataset`) with dynamic in-memory semantics (`ADR-0057`).
- **Boundary Wall:** Produces validated geospatial blocks and prepared datasets; knows nothing about neural network architectures, optimizers, or training loops.

---

### 4.7 `models`: Modular Segmentation Architecture Engine

- **Public Surface:** `landseg.models` (`factory`, `core`, `backbones`, `frames`)
- **Responsibility:** Assembles configurable multi-head segmentation neural networks conforming to `core.ModelProtocol`.
- **Subsystems & Expected Behavior:**
  - **`core`:** Implements domain metadata handling, `concat` and `film` feature conditioners, multi-head task decoders (`heads`), and numerical/shape safety guards (`safety`).
  - **`backbones`:** Builds spatial encoder-decoder bodies (`unet`, `unetpp`, `unetppp`) and bottleneck blocks (standard convolutional and transformer bottlenecks per `ADR-0040`), guaranteeing spatial resolution alignment across skip connections.
  - **`frames` & `factory`:** Wraps backbones with conditioners and multi-head outputs into complete segmentation frames (`unet` frame) via `ModelFactory`, guaranteeing valid forward/backward gradient flow and `state_dict` save/load equivalence.
- **Boundary Wall:** Pure PyTorch module assembly and tensor forward passes. Never reads rasters from disk, manages dataloaders, or runs optimization loops.

---

### 4.8 `session`: Training, Evaluation, and State Execution Engine

- **Public Surface:** `landseg.session` (`contracts`, `data`, `engine`, `orchestration`)
- **Responsibility:** Drives stateful model training, validation, and evaluation over prepared datasets with deterministic checkpointing and observer instrumentation.
- **Subsystems & Expected Behavior:**
  - **`contracts`:** Defines phase schemas (`phases`), batch/dataset interfaces (`data`), and observer event hooks (`observer`).
  - **`data`:** Builds dataset views, collates multi-input/multi-head batches (`collate`), and infers RAM-aware split preload and block-level LRU caching strategies (`memory`).
  - **`engine`:** Executes forward/backward optimization steps, learning-rate schedules, multitask and ecological regularization losses (`ADR-0017`, `ADR-0043`, `ADR-0053`), and extended validation metrics (`ADR-0042`).
  - **`orchestration`:** Exposes generator-based phase execution (`ADR-0028`), dispatches lifecycle events to callbacks/dashboards (`ADR-0031`, `ADR-0033`), and guarantees deterministic checkpoint save/resume state recovery.
- **Boundary Wall:** Operates on `ModelProtocol` instances and prepared dataset views; never performs geospatial warping, preflight lineage checks, or MLOps registry promotion.

---

### 4.9 `inference`: Strip-Bounded Tiled Production Inference Engine

- **Public Surface:** `landseg.inference` (`blending`, `protocols`, `runner`, `tiled`)
- **Responsibility:** Drives bounded-RAM, overlap-blended tiled scoring over streaming normalized windows independently of training/evaluation state.
- **Expected Behavior:**
  - **`TiledInferenceEngine` & `build_blend_window`:** Accumulates weighted `float32` logits across rolling row strips using selectable spatial kernels (`hann`, `cosine`, `center_crop`), applies device-aware AMP, emits 1-based (default) or 0-based class maps plus optional confidence and normalized entropy maps, and preserves nodata masks.
  - **`TiledInferencer` & `build_inferencer`:** Provides a streaming generator runner over structural `TileWindowLike` windows and `InferenceConfigShape` settings, tracking `tile_count` and restoring restricted model heads on normal exit or early close.
- **Boundary Wall:** Depends solely on `core` and `runtime` (matching `models`). Contains zero `rasterio`, `geopipe`, `configs`, `mlops`, `matplotlib`, or `pandas` imports.

---

### 4.10 `mlops`: Model Packaging, Registry, and Inference Portability

- **Public Surface:** `landseg.mlops` (`pyfunc`, `registry`, `storage`)
- **Responsibility:** Packages trained checkpoints with their data/schema contracts into portable inference artifacts and manages model registration and promotion.
- **Expected Behavior:**
  - Wraps a trained model checkpoint and its `core` schema (optionally embedding `image_stats` and `class_names` in `pyfunc_model_meta/v0.2.0` while keeping `v0.1.0` readable) into a self-contained `pyfunc` inference interface and URI loader (`load_pyfunc_inference_bundle`) requiring no training-time session state.
  - Registers baseline and sweep-candidate models with full provenance metadata (`registry`), persists/loads model bundles across storage backends (`storage`), and resolves promoted model versions deterministically (`ADR-0071`, `ADR-0072`).
- **Boundary Wall:** Packages and serves already-trained models. Never executes training epochs, spatial ETL, or hyperparameter sweeps.

---

### 4.11 `execution`: Preflight Gatekeeping, Pipelines, and Workflows

- **Public Surface:** `landseg.execution` (`executor`, `preflight`, `pipelines`, `workflows`)
- **Responsibility:** Orchestrates single-stage pipelines and multi-stage workflows while enforcing preflight readiness and cache/lineage invariants.
- **Expected Behavior:**
  - **`preflight`:** Evaluates contracts, filesystem permissions, hardware availability, ledger state, upstream lineage, model compatibility, and retention policies—emitting a structured readiness report and blocking execution on critical failures.
  - **`executor` & `pipelines`:** Dispatches individual stages (`world_grid`, `data_harmonize`, `data_ingest`, `data_prepare`, `model_train`, `model_evaluate`, `model_predict`), skips redundant work when valid cached artifacts match input signatures (`ADR-0048`), and halts cleanly on failure without marking incomplete outputs valid.
  - **`workflows`:** Sequences multi-stage workflows (`e2e_intake`, `batch_ingest`, `diagnose_overfit`, `e2e_experiment`, `study_baseline`, `study_sweep`, `study_analysis`) and propagates structured results.
- **Boundary Wall:** Coordinates *when* and *in what order* stages run. Delegates all spatial math to `geopipe`, model creation to `models`, and training loops to `session`.

---

### 4.12 `adapters`: Programmatic Python API and CLI Translation Layer

- **Public Surface:** `landseg.adapters` (`api`, `cli`)
- **Responsibility:** Translates user-facing Python calls, notebook configurators, and CLI arguments into validated `configs` and `execution` invocations.
- **Expected Behavior:**
  - **`api`:** Provides typed configurators (`world_grid`, `data_harmonize`, `data_ingest`, `data_prepare`, `model_train`, `model_predict`, `study_baseline`, `study_sweep`) that build valid `RootConfig` objects without exposing Hydra internals.
  - **`cli`:** Parses CLI flags, recipe profiles, and dotlist overrides (`resolver`) into the exact same validated config and `execution` pipeline path used by the Python API.
- **Boundary Wall:** Thin outer translation layer only. Contains zero domain algorithms, zero direct artifact I/O, and zero duplicate validation logic.

---

### 4.13 `study`: Baseline Studies, Catalogs, and Hyperparameter Sweeps

- **Public Surface:** `landseg.study` (`baseline`, `catalog`, `sweep`, `analysis`)
- **Responsibility:** Executes multi-seed baseline studies, maintains the append-only `BaselineCatalog`, anchors Optuna hyperparameter sweeps to baseline entries, and promotes winning candidates through `FixedTrial` replay (`ADR-0071`, `ADR-0072`).
- **Expected Behavior:**
  - Executes and resumes deterministic multi-seed baselines while recording `RunRecord` and `BaselineCatalogEntry` provenance without leaking held-out `test` metrics into search or selection.
  - Hydrates baseline-anchored sweeps (`resolve_sweep_anchor`), enforces `data_identity` and `selection_metric` parity, persists self-contained `SweepSummary` envelopes, and promotes candidates back into multi-seed confirmation runs (`resolve_promoted_baseline_config`).
- **Boundary Wall:** Pure study orchestration and catalog accounting over `session`, `artifacts`, `configs`, and `core`. Never imports `execution` or `mlops`.

---

### 4.14 `visual`: Headless Diagnostic Plotting and Colorization

- **Public Surface:** `landseg.visual` (`color`, `curves`, `diagnostics`, `preview`, `spatial`)
- **Responsibility:** Renders pure headless matplotlib figures, semantic palettes, confusion matrices, training curves, and spatial layouts from in-memory tensors, arrays, and explicit paths.
- **Expected Behavior:**
  - Colorizes categorical class masks and continuous fields deterministically using canonical palettes without mutating input tensors.
  - Renders training curve, per-class diagnostic, prediction preview, and grid layout figures headlessly (`Agg`-compatible) to explicit output paths or figure objects.
- **Boundary Wall:** Pure presentation layer over `core` and `runtime`. Never imports `artifacts`, `geopipe`, `models`, `session`, `execution`, or `mlops`, and never performs run discovery or ad-hoc directory globbing.

---

## 5. Cross-Cutting System Invariants

| Invariant | Governing ADRs | Enforcement Mechanism |
| :--- | :--- | :--- |
| **Canonical World Grid Alignment** | `ADR-0001`, `ADR-0002`, `ADR-0055` | All spatial tiles and `DataBlock`s are indexed by canonical grid coordinates; misaligned extents fail in `geopipe` contracts. |
| **Single-File Artifact Envelopes** | `ADR-0054`, `ADR-0063` | Stage artifacts are written atomically as self-describing envelopes via `artifacts` scratch staging before ledger registration. |
| **Lineage & Cache Consistency** | `ADR-0048`, `ADR-0060`, `ADR-0064` | Downstream stages verify upstream artifact hashes and schema versions in `PreflightEngine` before execution or cache reuse. |
| **Auxiliary Experiment Root Isolation** | `ADR-0067`, `ADR-0070` | Read-only shared datasets can reside in an auxiliary root while mutable session checkpoints, logs, and sweeps write to the active experiment root. |
| **Baseline-Anchored Reproducibility** | `ADR-0071`, `ADR-0072` | Sweeps and candidate promotions reference an immutable baseline study record and deterministic seed configuration. |

---

## 6. Verification Strategy and TDD Contract

The test suite under `tests/` mirrors this module architecture in two layers:

```text
tests/
├── conftest.py                      # Deterministic seeds, synthetic fixtures, tmp artifact roots
├── fixtures/                        # Synthetic GeoTIFFs, minimal RootConfigs, protocol stubs
├── unit/                            # Fast, deterministic boundary contract tests
│   ├── test_00_guards.py            # AST check enforcing public-surface imports & tier rules
│   ├── test_core.py                 # Section 4.1 contract
│   ├── test_configs.py              # Section 4.2 contract
│   ├── test_runtime.py              # Section 4.3 contract
│   ├── test_artifacts.py            # Section 4.4 contract
│   ├── test_knowledge.py            # Section 4.5 contract
│   ├── test_inference.py            # Section 4.9 contract
│   ├── test_mlops.py                # Section 4.10 contract
│   ├── test_adapters.py             # Section 4.12 contract
│   ├── test_study.py                # Section 4.13 contract
│   ├── test_visual.py               # Section 4.14 contract
│   ├── execution/                   # Section 4.11 contract (3 files: preflight/ETL, model/session, study)
│   ├── geopipe/                     # Section 4.6 layered suite (5 files)
│   ├── models/                      # Section 4.7 layered suite (3 files)
│   └── session/                     # Section 4.8 layered suite (3 files)
└── integration/                     # Multi-stage pipelines & E2E workflows on synthetic data
```

### TDD Rules for New Features and Refactors

1. **Test the Boundary, Not the File:** Every unit test in `tests/unit/` must import from a first-class package surface (or designated `geopipe` / `models` / `session` subsystem surface) and assert the behavioral contracts in Section 4.
2. **Red-Green-Refactor at the Module Edge:** When adding a capability (e.g., a new preflight check, conditioner, or partition operator), update `configs`/`core` first, add a failing behavioral test in the owning module's unit suite, and implement behind the public surface.
3. **Internal Refactor Freedom:** Splitting, merging, or renaming internal files inside a package must pass `tests/unit/` without test modifications as long as the Section 4 behavioral contract holds.

---

## 7. Key Architecture Decision Records (ADRs)

| Scope | ADRs | Focus |
| :--- | :--- | :--- |
| **Core & Boundaries** | `ADR-0001`, `ADR-0011`, `ADR-0037`, `ADR-0069` | Grid/domain decoupling, module boundary hardening, data model contracts |
| **Configs & Adapters** | `ADR-0008`, `ADR-0010`, `ADR-0029`, `ADR-0038`, `ADR-0046`, `ADR-0061` | Hydra structured schemas, dual CLI/API surfaces, modular recipes |
| **Artifacts & Storage** | `ADR-0002`, `ADR-0007`, `ADR-0014`, `ADR-0063`, `ADR-0067`, `ADR-0070` | Grid-keyed caching, artifact lifecycle, single-file envelopes, auxiliary roots |
| **Geopipe ETL** | `ADR-0050`–`ADR-0051`, `ADR-0054`–`ADR-0057`, `ADR-0059`, `ADR-0062`, `ADR-0065` | Harmonization, canonical blocks, dynamic dataset semantics, incremental ingestion |
| **Models & Losses** | `ADR-0015`, `ADR-0017`, `ADR-0040`–`ADR-0041`, `ADR-0043`, `ADR-0053` | Transformer bottlenecks, multi-head outputs, spectral/spatial/ecological losses |
| **Session & Studies** | `ADR-0018`–`ADR-0028`, `ADR-0030`–`ADR-0036`, `ADR-0058`, `ADR-0071`–`ADR-0072` | Generator runner, observer callbacks, baseline & sweep studies |
| **Execution & Quality** | `ADR-0048`–`ADR-0049`, `ADR-0060`, `ADR-0064`, `ADR-0066`, `ADR-0068`, `ADR-0073`, `ADR-0074` | Explicit dependencies, preflight validation, cloud raster hardening, boundary-contract testing, tiled GeoTIFF inference |