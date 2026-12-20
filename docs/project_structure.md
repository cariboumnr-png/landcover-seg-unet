## Current Project Structure

Last updated: 2026-12-20

This document summarizes the repository's current package layout and the main
responsibility of each area. It favors the working boundaries that matter when
adding or moving code over a fully exhaustive file listing.

```text
./
|-- docs/                         Project documentation, diagrams, and ADRs
|   |-- ADRs/                     Architecture decision records
|   |-- images/                   Documentation images
|   |-- ARCHITECTURE.md           First-class module boundaries and TDD contracts
|   |-- data_preparation.md       Data preparation guide
|   |-- preflight_readiness.md    Pre-flight readiness and diagnostic guide
|   |-- repo_conventions.md       Coding standards, docstrings, and hygiene rules
|   |-- workflow_chart.md         High-level workflow chart
|   `-- project_structure.md      This file
|
|-- experiment/                   Ignored local experiment I/O
|   |-- artifacts/                Generated grids, manifests, catalogs, sweeps
|   |-- input/                    Local experiment inputs
|   |-- predictions/              Geospatial tiled inference outputs
|   |-- preflight/                Exported pre-flight readiness reports
|   `-- sessions/                 Training, evaluation, and diagnostic runs
|
|-- knowledge/                    Curated ecological domain knowledge & embeddings
|   |-- ontario_tree_species_profiles.csv
|   |-- ontario_tree_species_grouped_profiles.csv
|   |-- embeddings/               Precomputed PyTorch tensors & similarity matrices
|   `-- README.md
|
|-- notebooks/
|   |-- 00_raster_mosaic.ipynb    Virtual raster mosaic assembly demo
|   |-- 00_dataset_manifest.ipynb Dataset manifest construction & validation demo
|   |-- 01_data_ingestion.ipynb   World grid, harmonization, and data blocks pool ingestion demo
|   |-- 01_data_preparation.ipynb Session data preparation (schemes & splits) demo
|   |-- 02_model_train.ipynb      End-to-end model training demo
|   |-- 03_study_baseline.ipynb   Reproducible multi-seed baseline study & catalog demo
|   |-- 03_study_sweep.ipynb      Optuna hyperparameter sweep demo
|   `-- 04_model_predict.ipynb    Tiled geospatial GeoTIFF prediction demo
|
|-- src/landseg/                  Installable Python package
|   |-- adapters/                 External entry surfaces
|   |-- artifacts/                Artifact paths, lifecycle policy, payload IO, checkpoints
|   |-- configs/                  Hydra YAML configs and structured schema dataclasses
|   |-- core/                     Project-wide contracts and result types
|   |-- execution/                Pipeline registry and top-level execution dispatch
|   |-- geopipe/                  Geospatial rasters subsystem, grid, harmonize, ingest, prepare
|   |-- inference/                Strip-bounded tiled production inference engine and runner
|   |-- knowledge/                Domain taxonomy validation, species embeddings, similarity matrices
|   |-- mlops/                    Cloud volume storage, environment probing, Unity Catalog registry
|   |-- models/                   Model frames, backbones, heads, conditioning, factories
|   |-- runtime/                  Hardware detection, platform environment, concurrency, logger, validator, interactive widgets
|   |-- session/                  Runtime session construction, orchestration, and engines
|   |-- study/                    Sweep and post-run study analysis utilities
|   |-- testing/                  Synthetic geospatial raster and dataset generators
|   |-- visual/                   Palette colorization, training curves, prediction previews, diagnostic heatmaps, spatial layouts
|   |-- py.typed                  PEP 561 type annotation marker
|   |-- _constants.py             Shared constants
|   |-- _lazy.py                  Shared PEP 562 lazy-export helper (attach)
|   `-- __init__.py
|
|-- configs/                      Task-oriented modular recipes
|   |-- data_harmonize.yaml       Harmonization recipe
|   |-- data_ingest.yaml          Ingestion recipe
|   |-- data_prepare.yaml         Preparation recipe
|   |-- diagnose_overfit.yaml     Overfit diagnostic recipe
|   |-- end_to_end/               Composite workflow recipes
|   |-- model_evaluate.yaml       Evaluation recipe
|   |-- model_predict.yaml        Tiled GeoTIFF prediction recipe
|   |-- model_train.yaml          Model training recipe
|   |-- study_analysis.yaml       Study analysis recipe
|   |-- study_baseline.yaml       Reproducible baseline study & catalog recipe
|   |-- study_sweep.yaml          Study sweep recipe
|   `-- world_grid.yaml           World grid recipe
|
|-- scripts/                      Helper scripts and entry points
|   |-- build_raster_mosaic.py    Cross-UTM / multi-tile virtual raster mosaic CLI
|   |-- build_species_embeddings.py Species profile embedding generation CLI
|   |-- generate_dummy_data.py    Local dummy dataset generator script
|   `-- run.py                    Bootstrap script for VM/Databricks executions
|
|-- tests/                        Unit and integration test suites
|   |-- README.md                 Test suite index, contracts, and fixture reference (FR: `README_fr.md`)
|   |-- conftest.py               Root hooks, layer markers, and lightweight fixtures
|   |-- fixtures/                 Canonical synthetic raster and domain fixture builders
|   |-- integration/              Multi-stage pipeline and E2E workflow suites
|   `-- unit/                     Boundary-contract unit suites, arch guards, and subsystem suites (`execution/`, `geopipe/`, `models/`, `session/`)
|
|-- pyproject.toml                Package metadata and `landseg` console entry point
|-- README.md                     Project overview
`-- CONTRIBUTING.md               Contribution notes
```

### Package Layout

```text
src/landseg/
|-- adapters/
|   |-- api/
|   |   |-- api.py                Programmatic API facade
|   |   `-- configurators/        API helpers for ingest, prepare, and train flows
|   `-- cli/
|       |-- cli.py                Hydra-driven CLI implementation
|       `-- resolver.py           CLI config resolution helpers
|
|-- artifacts/
|   |-- checkpoint.py             Checkpoint save/load helpers
|   |-- controller.py             Policy-driven artifact resolve/build/rebuild logic
|   |-- ledger.py                 Fingerprint calculation and run collision detection
|   |-- paths/                    Side-effect-free artifact path handles (`prediction.py`, session resolver)
|   |-- policy.py                 Artifact lifecycle rules
|   `-- storage/                  Sequential archive persistence (npzio) and local scratch staging
|
|-- configs/
|   |-- hydra/
|   |   |-- config.yaml           Hydra composition entry point
|   |   |-- command/              data-harmonize, data-ingest, data-prepare, train, eval, study configs
|   |   |-- data/                 Harmonization, ingestion, and preparation defaults
|   |   |-- inference/            Tiled production inference defaults
|   |   |-- models/               Model architecture defaults
|   |   |-- session/              Dataloader, engine, task, and orchestration configs
|   |   `-- study/                Study/sweep defaults
|   `-- schema/
|       |-- base.py               Base schema classes and validation helpers
|       |-- root.py               Root structured config schema
|       |-- data/                 Geospatial stage config schemas
|       |-- inference/            Tiled production inference config schema
|       |-- models/               Model architecture config schemas
|       |-- session/              Session runtime config schemas
|       `-- study/                Study and sweep config schemas
|
|-- core/
|   |-- data_specs.py             Runtime data specification contract
|   |-- model_protocol.py         Model behavior protocol
|   `-- session_results.py        Structured session outputs
|
|-- execution/
|   |-- executor.py               Unified command dispatcher entry point
|   |-- pipelines/                Atomic stage execution pipelines
|   |   |-- base.py               ExecutionPipeline template and lifecycle runner
|   |   |-- world_grid.py         World grid generation pipeline
|   |   |-- data_harmonize.py     Data harmonization pipeline
|   |   |-- data_ingest.py        Data ingestion pipeline
|   |   |-- data_prepare.py       Data preparation pipeline
|   |   |-- model_train.py        Training pipeline
|   |   |-- model_evaluate.py     Evaluation pipeline
|   |   `-- model_predict.py      Tiled GeoTIFF prediction pipeline
|   |-- preflight/                Declarative catalog-driven readiness engine
|   |   |-- checks/               Categorized checks (contracts, filesystem, hardware, ledger, lineage, model, policy)
|   |   |-- catalog.py            Declarative target suite registry and ProbeSpec
|   |   |-- context.py            InspectionContext bundling config and resolved paths
|   |   |-- engine.py             Unified inspection engine and fail-fast assertions
|   |   |-- reporter.py           Terminal dashboard formatting and report export
|   |   `-- schema.py             Probe result, preflight result, and status models
|   `-- workflows/                Composite multi-stage orchestration workflows
|       |-- batch_ingest.py       Batch harmonization to block pool ingestion
|       |-- diagnose_overfit.py   Overfit diagnostic workflow
|       |-- e2e_intake.py         Continuous data intake workflow (harmonize + ingest)
|       |-- e2e_experiment.py     Full lifecycle experiment workflow (grid -> train)
|       |-- study_baseline.py     Multi-seed baseline study and catalog workflow
|       |-- study_sweep.py        Hyperparameter sweep orchestration workflow
|       `-- study_analysis.py     Study result analysis workflow
|
|-- geopipe/
|   |-- contracts/                Central pipeline summary and report schemas
|   |-- core/                     Core abstractions, catalogs, coords, and grid layout
|   |-- grid/                     World grid construction, lifecycle, logger, and validators
|   |-- harmonize/                Reprojection, manifest compiler, context, logger, and validators
|   |   |-- manifest/             Manifest schema, normalizer, and compiler
|   |   |-- processor/            Composition routing, feature/label readers, processor
|   |   |-- context.py            Harmonization upstream context builder
|   |   |-- logger.py             Harmonization stage structured logger
|   |   `-- pipeline.py           Harmonization stage runner
|   |-- ingest/                   Canonical data blocks, domain maps, context, logger, and validators
|   |   |-- blocks/               Block assembly, manifests, mapping, pipeline
|   |   |-- domains/              Domain raster mapping, PCA, and lifecycle
|   |   |-- context.py            Ingestion upstream context builder
|   |   |-- logger.py             Ingestion stage structured logger
|   |   `-- pipeline.py           Ingestion stage runner
|   |-- prepare/                  In-memory view, partitioning, materialization, and validators
|   |   |-- dataset/              In-memory dataset view, catalog, semantics
|   |   |-- partition/            Spatial AOI integration, splitting, scoring
|   |   |-- materialize/          Welford image stats, label stacks, saving
|   |   |-- context.py            Preparation upstream context builder
|   |   |-- logger.py             Preparation stage structured logger
|   |   `-- pipeline.py           Preparation stage runner
|   |-- rasters/                  Centralized raster operations and I/O abstraction
|   |   |-- _types.py             Window, DatasetInfo, Affine, and BoundingBox types
|   |   |-- geometry.py           CRS, resolution, and overlap bounds verification
|   |   |-- io.py                 read_raster, read_rasters, read_window, get_info
|   |   |-- mask.py               Valid pixel mask generation
|   |   |-- mosaic.py             Virtual raster mosaic assembly
|   |   |-- normalize.py          Shared per-band z-score normalization kernel
|   |   |-- stack.py              Multi-channel raster stacking
|   |   |-- tiling.py             Overlap-tiled window streaming and band resolution
|   |   |-- vrt.py                Virtual raster writing and VRT tag parsing
|   |   |-- warp.py               Reprojection, warping, and bounds transforms
|   |   `-- writer.py             Scratch-staged tiled BigTIFF strip writer
|   |-- diagnostic.py             Diagnostic single-block DataSpecs builder
|   |-- factory.py                DataSpecs factory
|   |-- stages.py                 Public geospatial ETL stage execution runners
|   `-- validation.py             Public pre-flight and stage contract validation facade
|
|-- inference/
|   |-- blending.py               Spatial blend weight kernels (`hann`, `cosine`, `center_crop`)
|   |-- protocols.py              Structural `TileWindowLike` and `InferenceConfigShape` contracts
|   |-- runner.py                 Streaming `TiledInferencer` generator runner and factory
|   `-- tiled.py                  Strip-bounded overlap-blended `TiledInferenceEngine`
|
|-- knowledge/
|   |-- embeddings.py             Sentence Transformer embedding tensors and similarity matrices
|   |-- resolver.py               Knowledge directory resolution and taxonomy discovery
|   `-- taxonomy.py               Species taxonomy schema and specifications validation
|
|-- models/
|   |-- backbones/
|   |   |-- base.py               Backbone base abstractions
|   |   |-- factory.py            Backbone construction
|   |   `-- unet/                 UNet, UNet++, UNet+++ bodies and components
|   |-- core/
|   |   |-- conditioner/          Concatenation and FiLM conditioning
|   |   |-- config.py             Model config structures
|   |   |-- domains.py            Domain-related model helpers
|   |   |-- heads.py              Prediction head components
|   |   `-- safety.py             Model safety/validation helpers
|   |-- frames/                   Full model frames that wire backbones and heads
|   `-- factory.py                Top-level model construction
|
|-- runtime/
|   |-- concurrency.py            Core-aware worker pool sizing and parallel execution
|   |-- hardware.py               Device detection, memory querying, and capability probes
|   |-- interactive.py            Notebook widgets and safe training session interrupt handling
|   |-- logger.py                 Unified logging and structured reports
|   |-- platform.py               Cluster environment discovery, Databricks introspection, git lineage
|   |-- seeding.py                Deterministic RNG seeding and DataLoader worker seed helpers
|   `-- validator.py              Zero-dependency primitive validation functions
|
|-- session/
|   |-- contracts/                Shared data, observer, and phase protocols
|   |-- data/                     Dataset, collation, memory, and dataloader construction
|   |-- engine/
|   |   |-- builder.py            Engine composition and epoch-runner construction
|   |   |-- batch/                Per-batch state, objectives, and execution
|   |   |-- epoch/                Epoch runner, builder, and train/evaluation policies
|   |   |-- optim/                Optimizer and scheduler construction
|   |   `-- tasks/                Heads, constraints, losses, metrics, and regularization
|   |-- instrumentation/
|   |   |-- builder.py            Callback dispatcher construction
|   |   |-- callbacks/            Callback dispatch, logging, and tracking hooks
|   |   |-- dashboards/           TensorBoard and MLflow dashboard adapters
|   |   `-- formatters/           Report rendering and formatting
|   |-- orchestration/
|   |   |-- builder.py            Session orchestration construction
|   |   |-- catalog.py            Structured checkpoint index and final-checkpoint policy
|   |   |-- policy/               Epoch and phase policies
|   |   |-- run_record.py         Immutable run identity and terminal outcome envelope
|   |   `-- runner/               Continuous and curriculum runners
|   |-- factory.py                Session factory
|   |-- logger.py                 Session-scoped logging
|   `-- preview.py                Preview inference and representative block selection
|
|-- study/
|   |-- analysis/                 SweepSummary envelopes and trial ranking/Pareto helpers
|   |-- baseline/                 Multi-seed baseline execution, resumption, and sweep promotion
|   |-- catalog/                  Append-only baseline catalog (v0.2.0) and entry comparison
|   `-- sweep/                    Baseline-anchored Optuna sweeps, presets, and FixedTrial replay
|
|-- testing/
|   |-- pre_harmonize.py          Synthetic pre-harmonization GeoTIFF and manifest generator
|   |-- pre_mosaic.py             Synthetic multi-tile GeoTIFF generator for mosaic demos
|   `-- tiff.py                   Low-level synthetic GeoTIFF writer helpers
|
|-- visual/
|   |-- color.py                  Canonical palettes and categorical/continuous colorization
|   |-- curves.py                 Multi-head loss and metric curve plotting
|   |-- diagnostics.py            Confusion matrix and per-class performance evaluation plotting
|   |-- preview.py                Qualitative segmentation preview and error highlight rendering
|   `-- spatial.py                World grid layout, class pixel frequency, and spectral composite plotting
```

### Current Boundary Notes

- `adapters/` is intentionally thin: it translates external API/CLI inputs into
  configured execution calls.
- `execution/` owns named pipeline dispatch; stage-specific work is delegated to
  `geopipe/`, `session/`, `models/`, `artifacts/`, and `study/`.
- `configs/hydra/` stores runtime YAML composition, while `configs/schema/`
  stores the structured Python config contracts.
- `geopipe/` owns geospatial data preparation up to `DataSpecs`; model training
  data loading begins under `session/data/`.
- `geopipe/rasters/` acts as the exclusive, centralized abstraction for all
  low-level raster I/O, window reading, resolution/CRS verification, and
  reprojection, eliminating direct raster library calls across other stages.
- `knowledge/` provides decoupled ecological domain assets, taxonomy validation,
  and species embedding spaces, configured via `execution.knowledge_dir`.
- `models/` owns neural network construction only. Training objectives, metrics,
  optimizer setup, and task wiring live under `session/engine/`.
- `session/` is the main runtime layer. `factory.py` selects a session runner;
  `data/` builds loaders, `engine/` composes batch and epoch execution, and
  `orchestration/` selects continuous or curriculum training.
- `session/contracts/` provides the shared data, observer, and phase protocols;
  package-level lazy exports are reserved for public consumers rather than
  internal sibling dependencies.
- Session Hydra configuration mirrors these boundaries: `dataloader` and the
  nested `engine` group (execution, optimization, schedule, and tasks) are
  distinct from `orchestration` monitoring, curriculum, and resume settings.
- `execution/pipelines/` orchestrates geospatial stages through public runners in
  top-level `landseg.geopipe` (`stages.py`), while `geopipe/` internal subpackages
  (`harmonize`, `ingest`, `prepare`) keep symmetric triads (`context.py`,
  `logger.py`, `pipeline.py`) governed by central `contracts/`.
- Task-oriented recipes in `configs/*.yaml` resolve directly into structured
  Hydra contracts without an intermediate translation layer.
- `execution/preflight/` is a declarative, catalog-driven readiness engine.
  Target readiness suites are defined as data in `catalog.py` and evaluated via
  categorized checks in `checks/`. Domain contract probes delegate through
  `geopipe/validation.py` (`landseg.geopipe.validate_*`).
- Preflight validation is diagnostic: passing preflight confirms prerequisite
  presence and path readiness but does not guarantee execution success. True
  execution gating is enforced by configuration schema validation (`configs/schema/`)
  and stage runtime context builders (`build_*_context`).
- Cross-package consumers (`execution/`, `scripts/`, `notebooks/`, `tests/`)
  import strictly via 2-segment lazy package facades (`landseg.<pkg>`, plus
  `landseg.adapters.{api,cli}`), enforced by `tests/unit/test_00_guards.py`.
- Package `__init__.py` facades delegate PEP 562 lazy resolution (`__getattr__`
  and `__dir__`) to `landseg._lazy.attach`, keeping `src/landseg/__init__.py`
  restricted to package metadata and empty markers free of exports.
- `visual/` is pure headless presentation over `core` contracts (`DataSpecs`,
  `InferStepResults`), in-memory step records, and explicit PNG paths (no
  `artifacts/` imports or directory discovery); fallback inference
  orchestration lives in `session/preview.py`.
