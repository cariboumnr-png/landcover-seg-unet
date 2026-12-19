## Current workflow

Last updated: 2026-12-19

```
[scripts/build_raster_mosaic]            (0 Raster Mosaicking – optional cross-UTM/tile assembly)
|
+--> [geopipe/rasters/mosaic]
|        (assemble adjacent GeoTIFFs into unified EPSG:3161 Virtual Raster .vrt)
|
+--> [grid/builder]                      (1 World Grid – canonical spatial definition)
|        |
|        +--> [geopipe/rasters/io]       (inspect reference raster metadata & bounds)
|        |
|        +--> [artifacts/controller]     (resolve/build/reuse grid artifact under policy)
|        |
|        `--> [grid/lifecycle]           (grid artifact persistence & validation)
|
+--> [geopipe/harmonize]                 (2 Data Harmonization – warp/resample rasters)
|        |
|        +--> [geopipe/rasters]          (warp, stack, mask, vrt via rasters subsystem)
|        |
|        +--> [harmonize/processor]      (composition routing & channel reading)
|        |
|        +--> [knowledge/taxonomy]       (validate target taxonomy specifications)
|        |
|        +--> [artifacts/controller]     (resolve/build/reuse harmonized raster batch)
|        |
|        `--> [geopipe/ledger]           (register batch run in harmonization_runs.json)
|
+--> [geopipe/ingest]                    (3 Data Ingestion – canonical block pool)
|        |
|        +--> [geopipe/rasters/io]       (grid-aligned window array reading)
|        |
|        +--> [geopipe/rasters/geometry] (resolution & overlap bounds checks)
|        |
|        +--> [ingest/blocks/assembler]  (slice raster tiles & domain features)
|        |
|        +--> [ingest/collision]         (evaluate collision policy: skip vs overwrite)
|        |
|        +--> [artifacts/controller]     (persist blocks into canonical pool catalog)
|        |
|        `--> [geopipe/ledger]           (register batch run in ingestion_runs.json)
|
+--> [geopipe/prepare]                   (4 Data Preparation – experiment datasets)
|        |
|        +--> [prepare/partitioner]      (geographic AOI splitting into train/val/test)
|        |
|        +--> [geopipe/rasters/geometry] (reproject AOI bounds for partition filtering)
|        |
|        `--> [artifacts/controller]     (persist manifests, normalization stats, DataSpecs)
|
+--> [models/factory]                    (5 Model construction & wiring)
|
+--> [session/factory]                   (6 Session construction boundary)
|        |
|        +--> [knowledge/resolver]       (resolve species embeddings & ecological similarity)
|        |
|        +--> [session/data]             (dataloaders and batching adapters)
|        |
|        +--> [session/engine]           (batch + epoch execution engines & loss objectives)
|        |
|        +--> [session/instrumentation]  (callbacks, logging, tracking, dashboards)
|        |
|        `--> [session/orchestration]    (lifecycle management and phase transitions)
|
+--> [execution/preflight]               (7 Pre-Flight Readiness Validation Engine)
|        |                               (non-destructive dry-run inspection)
|        +--> [probes/lineage]           (upstream pipeline prerequisites & ledgers)
|        +--> [probes/filesystem]        (directory writability & artifact overwrites)
|        +--> [probes/domain]            (spatial grid CRS/origin, raw manifests, model)
|        +--> [probes/hardware]          (CUDA/CPU detection, VRAM headroom estimation)
|        `--> [reporter]                 (120-col terminal dashboard & JSON export)
|
+--> [execution/executor]                (8 Execution Dispatch Layer: command=<name>)
         |                               (resolves task recipes configs/*.yaml)
         +--> [execution/pipelines]      (8a Atomic Pipelines – 1:1 execution invariant)
         |        |
         |        +--> [WorldGridGeneration]   (build & persist world grid)
         |        +--> [DataHarmonization]     (warp single raw raster batch)
         |        +--> [DataIngestion]         (ingest single batch into pool)
         |        +--> [DataPreparation]       (partition pool into DataSpecs)
         |        +--> [ModelTraining]         (full model training session)
         |        +--> [ModelEvaluation]       (single-pass checkpoint evaluation)
         |        `--> [ModelPrediction]       (tiled overlap-blended GeoTIFF inference)
         |
         `--> [execution/workflows]      (8b Composite Multi-Run Workflows)
                  |
                  +--> [batch_ingest]          (resolve ledger queue & loop ingestion)
                  +--> [diagnose_overfit]      (minimal-scope end-to-end diagnostic)
                  +--> [e2e_intake]            (continuous intake: harmonize + ingest)
                  +--> [e2e_experiment]        (full lifecycle: grid -> train)
                  +--> [study_baseline]        (multi-seed baseline, promotion & catalog)
                  +--> [study_sweep]           (baseline-anchored Optuna study trials)
                  +--> [study_analysis]        (SweepSummary reporting & trial metrics)
                  `--> [default]               (system-wide preflight audit)
```
---

### Interpretation notes (updated)

- All foundation build steps (grid, harmonize, ingest, prepare) remain pure,
  deterministic, and side-effect free in computation.

- Low-level raster manipulation, window reading, resolution/CRS verification,
  and bounds transforms are centralized in `geopipe.rasters`. Individual pipeline
  stages do not natively import raw raster library dependencies.

- All artifact reuse, rebuild, overwrite, and validation decisions are
  centralized through `artifacts.controller`, enforcing policy-driven
  lifecycle management.

- Run ledgers (`harmonization_runs.json`, `ingestion_runs.json`) track
  batch history, run fingerprints, and collision resolutions.

- Downstream stages operate on resolved artifacts, not on recomputed or
  implicit intermediates.

- Ecological knowledge assets (species taxonomies, precomputed embeddings,
  and cosine similarity matrices) are decoupled under `landseg.knowledge`
  and configured via `execution.knowledge_dir`.

- `DataSpecs` and model construction occur strictly before the session
  boundary and are treated as fully-resolved, immutable inputs.

- Session construction is centralized in `session/factory` and owns:
  - data interface construction (dataloaders, samplers)
  - component assembly (model bindings, losses, optimizers)
  - runtime state initialization
  - callback and instrumentation binding
  - execution engine instantiation
  - lifecycle orchestration setup

- Session internals are fully configured prior to execution; no
  structural mutation occurs during runtime.

- Execution engines operate on injected state and components and do
  not encode configuration or lifecycle decisions.

- Lifecycle control (train/validate phases and transitions) is handled
  by session orchestration, not by pipelines.

- Pre-flight readiness validation (`execution.preflight`) provides a
  non-destructive inspection engine capable of validating prerequisites,
  storage writability, domain contracts, ledgers, and compute resources
  before any heavy pipeline or workflow compute is dispatched. These checks
  are diagnostic rather than authoritative; actual execution gating is
  enforced by configuration schemas and stage context builders (`build_*_context`).

- The execution layer enforces a clear bifurcation between:
  - **Atomic pipelines** (`execution.pipelines`): dedicated runner classes
    (`WorldGridGeneration`, `DataHarmonization`, `DataIngestion`,
    `DataPreparation`, `ModelTraining`, `ModelEvaluation`, `ModelPrediction`) enforcing the
    strict 1-to-1 invariant (1 invocation $\rightarrow$ 1 target $\rightarrow$
    1 run directory $\rightarrow$ 1 report).
  - **Composite workflows** (`execution.workflows`): lightweight procedural
    functions coordinating multi-run loops (`batch_ingest`), intake
    (`e2e_intake`), full lifecycle runs (`e2e_experiment`), reproducible
    baselines and candidate promotion (`study_baseline`), baseline-anchored
    optimization sweeps (`study_sweep`), diagnostics (`diagnose_overfit`), or
    analyses (`study_analysis`).

- Configuration is driven by task-oriented modular recipes in `configs/*.yaml`
  resolving directly into structured Hydra config schemas.

- The system maintains a unidirectional dependency flow:
  `geopipe (ETL) → artifacts → models → session → execution (preflight, pipelines, workflows)`

- This structure ensures:
  - reproducibility via explicit artifact and ledger tracking
  - fail-fast safety through non-destructive pre-flight validation
  - strict separation of build-time vs runtime concerns
  - composable and predictable pipelines
  - deterministic reconstruction from configs + artifacts