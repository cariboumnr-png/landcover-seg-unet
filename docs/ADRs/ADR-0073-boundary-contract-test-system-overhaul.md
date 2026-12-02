# ADR-0073: Boundary-Contract Test System Overhaul

**Status:** Accepted — Implemented<br>
**Date:** 2026-12-01<br>
**Supersedes:** [ADR-0049](ADR-0049-introduce-unit-test-system.md)<br>
**Related:**
[ADR-0011](ADR-0011-module-boundaries-overhaul.md),
[ADR-0060](ADR-0060-higher-level-workflow-orchestration-and-preflight-validation.md),
[ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md),
[ADR-0069](ADR-0069-first-class-module-boundary-hardening-and-subsystem-streamlining.md),
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md),
[ADR-0071](ADR-0071-reproducible-baseline-studies-and-model-catalog.md),
[ADR-0072](ADR-0072-baseline-anchored-sweeps-and-candidate-promotion.md)<br>

---

## 1. Context & Problem Statement

[ADR-0049](ADR-0049-introduce-unit-test-system.md) (July 2026) introduced the
initial `pytest` framework around a file-mirroring `tests/unit/` layout and a
three-tier test taxonomy. Since then,
[ADR-0054](ADR-0054-etl-first-architecture-and-artifact-renaming.md) through
[ADR-0072](ADR-0072-baseline-anchored-sweeps-and-candidate-promotion.md)
completely restructured `landseg` into strictly bounded first-class packages
communicating exclusively through public `__init__.py` facades, `core`
contracts, and `configs` schemas, culminating in the rewritten architectural
specification in [ARCHITECTURE.md](../ARCHITECTURE.md).

An empirical audit of the test suite against `docs/ARCHITECTURE.md` revealed six
structural misalignments that slow feedback loops and couple tests to internal
implementation details:

### 1.1. File-Mirroring Sprawl & Stale Artifacts
* `tests/` has grown to **156 Python files** and **1,011 test functions**,
  including **141 deeply nested file-mirroring unit test modules** (`geopipe/`:
  38, `session/`: 39, `execution/`: 14, `models/`: 9, `configs/`: 8,
  `runtime/`: 8, `artifacts/`: 7, `adapters/`: 5, `study/`: 4, `knowledge/`: 3,
  `mlops/`: 3, `visual/`: 3) alongside two stale empty directories
  (`tests/unit/utils/` and `tests/unit/notebooks/`).
* Mirroring internal leaf files rather than package boundaries causes internal
  refactors to break test imports even when package behavior is unchanged.

### 1.2. White-Box Coupling & Missing Architectural Guardrails
* Unit tests contain **271 deep internal imports** (and integration tests
  contain **17**), **37 files** carry `# pylint: disable=protected-access`, and
  unit tests execute **206 private `obj._x` attribute accesses**.
* `tests/unit/test_boundaries.py` runs only 10 narrow spot checks; no automated
  AST guard verifies the full 5-tier dependency DAG, peer engine isolation
  (`geopipe` / `models` / `session`), cross-package public-surface imports,
  package boundary walls, or repository conventions.

### 1.3. Mock Theater & Oversized Monolithic Test Files
* `tests/unit/execution/` relies on **162 `patch` / `monkeypatch` calls**
  across 12 of 14 files (`test_model_train.py`: 52 patches; `test_preflight.py`:
  36 patches across 1,083 lines), and `tests/unit/geopipe/` contains **60**
  patches—verifying internal helper call chains rather than public state and
  artifact transitions.

### 1.4. Eager Heavy Imports, Workspace Mutation & Slow Execution
* `tests/conftest.py` eagerly imports `rasterio` and `landseg.testing` and
  mutates `ROOT_DIR/experiment/input/` via `dummy_data_paths`.
* `tests/unit/conftest.py` eagerly imports `torch` and
  `landseg.geopipe.ingest.blocks.assembler`, burning **32.86s** in
  `_shared_block_files` setup even when running pure `models` unit tests
  (`core` + `models` alone take **43.8s**; the full `tests/unit/` suite
  exceeds **120s**).
* `pyproject.toml` declares no pytest markers and `.github/workflows/` has no
  automated PR test workflow.

---

## 2. Decision & Governing Invariants

We will overhaul the `tests/` suite to implement the **two-layer
boundary-contract verification strategy** defined in
[ARCHITECTURE.md](../ARCHITECTURE.md) Section 6, governed by five invariants:

```mermaid
flowchart TD
    CFG["tests/conftest.py<br>(Pure-stdlib hooks, auto-markers, tmp roots)"]
    FIX["tests/fixtures/<br>(Lazy configs, micro DataSpecs, protocol stubs, synthetic rasters)"]
    UNIT["tests/unit/<br>test_architecture_guards.py +<br>10 package suites + geopipe(5) / models(3) / session(3)"]
    INT["tests/integration/<br>Multi-stage workflows on isolated tmp_path_factory data"]

    CFG --> UNIT & INT
    FIX --> UNIT & INT
    UNIT --> INT
```

### Invariant 1: Two-Layer Boundary-Aligned Test Topology
The `tests/` directory will mirror `docs/ARCHITECTURE.md` Section 6 strictly:
`tests/conftest.py`, `tests/fixtures/`, `tests/unit/` (one unified
`test_architecture_guards.py`, single-file boundary suites for single-surface
packages, and layered subdirectories solely for `geopipe/` [5 files],
`models/` [3 files], and `session/` [3 files]), and `tests/integration/`. Unit
test modules will map to package/subsystem contracts, never 1-to-1 to private
implementation `.py` files.

### Invariant 2: Test the Boundary, Not the File (TDD Rules 1–3)
Every unit test in `tests/unit/` will import exclusively from a first-class
public package surface (`landseg.<pkg>`) or one of the designated subsystem
surfaces declared in `docs/ARCHITECTURE.md` Sections 4.6–4.8, asserting
Section 4's **Expected Behavior**. Splitting, merging, or renaming internal
files inside any package will pass `tests/unit/` without test modifications.

### Invariant 3: Automated AST Architecture & Convention Guards
`tests/unit/test_architecture_guards.py` will mechanically enforce on every run:
1. The reconciled 5-tier downward-only package dependency DAG and peer engine
   isolation (`geopipe`, `models`, `session`).
2. Strict 2-segment cross-package public-surface imports in `src/landseg/`.
3. Boundary wall purity (`core`, `configs`, `models`, `visual`, `adapters`,
   `study`, `testing`).
4. Artifact path ownership (`ADR-0070`, `ADR-0072`) and notebook facade rules.
5. Lazy `__getattr__` / `__all__` export resolution and ASCII sorting.
6. Repository conventions (20-line Crown Copyright header, no `np`/`pd`
   aliases, no script-local fixtures, `Given/When/Then` test docstrings) and
   TDD Rule 1 compliance across migrated boundary suites.

### Invariant 4: Protocol Stubs Over Mock Theater
Cross-package tests (`test_execution.py`, `test_adapters.py`,
`session/test_orchestration.py`) will inject lightweight, reusable protocol
stubs from `tests/fixtures/` (`MultiheadModelLike` stub, minimal `RootConfig`,
real `tmp_path` `ArtifactPaths`) rather than patching internal methods or
asserting private call chains. `patch` / `monkeypatch` will be restricted to
true external system boundaries (CUDA hardware probes, MLflow/Databricks SDKs,
OS/subprocess calls).

### Invariant 5: Zero-Pollution, Sub-30s Unit Execution
Root `tests/conftest.py` and `tests/unit/conftest.py` will perform zero eager
heavy imports (`torch`, `rasterio`, `mlflow`, `optuna`, `geopipe`) and zero
workspace mutations (`experiment/input/` will never be written by tests).
Canonical synthetic integration datasets will reside in session-scoped
`tmp_path_factory` directories, and neural unit suites will use canonical
micro-dimensions (`patch_size=32`, `base_ch=4`, `batch_size=2`) so the full
`tests/unit/` suite completes in under 30 seconds on CPU.

---

## 3. Target Architecture & Package Tier Matrix

### 3.1. Target `tests/` Layout
```text
tests/
├── conftest.py                      # Pure-stdlib hooks, auto-markers, deterministic seed, tmp roots
├── fixtures/                        # Lazy, modular shared test builders
│   ├── __init__.py
│   ├── configs.py                   # Minimal valid RootConfig / backbone / domain builders
│   ├── data.py                      # Pure in_memory_dataspecs + micro 32x32 disk DataSpecs
│   ├── models.py                    # Lightweight MultiheadModelLike protocol stub
│   └── rasters.py                   # Tiny synthetic GeoTIFF factory + isolated dummy data
├── unit/
│   ├── test_architecture_guards.py  # Tier DAG, peer isolation, public-surface, walls, lazy, conventions
│   ├── test_core.py                 # §4.1 contract
│   ├── test_configs.py              # §4.2 contract
│   ├── test_runtime.py              # §4.3 contract
│   ├── test_artifacts.py            # §4.4 contract
│   ├── test_knowledge.py            # §4.5 contract
│   ├── test_mlops.py                # §4.9 contract
│   ├── test_execution.py            # §4.10 contract (stubbed engines & real ArtifactPaths)
│   ├── test_adapters.py             # §4.11 contract
│   ├── test_study.py                # §4.12 contract
│   ├── test_visual.py               # §4.13 contract
│   ├── geopipe/                     # §4.6 layered suite (5 files)
│   │   ├── test_contracts_core.py
│   │   ├── test_rasters.py
│   │   ├── test_grid_harmonize.py
│   │   ├── test_ingest.py
│   │   └── test_prepare.py
│   ├── models/                      # §4.7 layered suite (3 files, micro 32x32 / base_ch=4)
│   │   ├── test_core.py
│   │   ├── test_backbones.py
│   │   └── test_frames_factory.py
│   └── session/                     # §4.8 layered suite (3 files)
│       ├── test_contracts_data.py
│       ├── test_engine.py
│       └── test_orchestration.py
└── integration/                     # Multi-stage pipelines & E2E workflows (public facades only)
    ├── conftest.py
    ├── test_e2e_intake.py
    ├── test_batch_ingest.py
    ├── test_e2e_experiment.py
    ├── test_diagnose_overfit.py
    ├── test_preflight_blocking.py
    ├── test_reproducibility.py
    ├── test_study_baseline.py
    ├── test_anchored_sweep_promotion.py
    └── test_mlops_publication.py
```

### 3.2. Reconciled Package Dependency Tiers (`src/landseg/`)
To lock the dependency DAG cleanly with zero exceptions, `docs/ARCHITECTURE.md`
will reconcile all 14 packages under `src/landseg/` into five strict tiers plus
test support, and normalize the 7 cross-package `landseg.runtime.validator`
imports to top-level `landseg.runtime`:

| Tier | Packages | Allowed Cross-Package Dependencies |
| :--- | :--- | :--- |
| **Tier 1: Contracts, Primitives & Schemas** | `core`, `runtime`, `configs` | `core` -> none; `runtime` -> none; `configs` -> `runtime` |
| **Tier 2: Storage, Priors & Presentation** | `artifacts`, `knowledge`, `visual` | `artifacts` -> Tier 1; `knowledge` -> Tier 1 + `artifacts`; `visual` -> `core`, `runtime` |
| **Tier 3: Domain & Compute Engines** | `geopipe`, `models`, `session` | Tiers 1–2 (`geopipe` -> `knowledge`; `session` -> `visual`); strict peer isolation |
| **Tier 4: Studies, MLOps & Control Plane** | `study`, `mlops`, `execution` | `study` -> Tiers 1–3 (`session`, never `mlops`/`execution`); `mlops` -> Tiers 1–3 + `study`; `execution` -> Tiers 1–4 |
| **Tier 5: Outer Adapters** | `adapters` | `core`, `configs`, `runtime`, `artifacts`, `execution` |
| **Support** | `testing` | `core`, `configs`, `runtime`, `artifacts` (never imported by production packages) |

---

## 4. Staged Migration Plan

Because collapsing 141 unit test files into 22 boundary-contract suites touches
every subsystem, execution will proceed in two staged PRs while keeping the
test suite green at every commit:

1. **PR 1 — Foundation, Guards & Single-File Boundary Suites (Phases 0–3)**:
   - **Phase 0**: Author Proposed `ADR-0073` and reconcile `docs/ARCHITECTURE.md`
     Sections 2, 4, 6, and 7.
   - **Phase 1**: Configure `--strict-markers` (`architecture`, `unit`,
     `integration`, `slow`) in `pyproject.toml`, remove stale `tests/unit/utils/`
     and `tests/unit/notebooks/`, introduce lazy `tests/fixtures/`, and decouple
     `tests/conftest.py`, `tests/unit/conftest.py`, and
     `tests/integration/conftest.py` from eager heavy imports and repo writes.
   - **Phase 2**: Normalize the 7 `landseg.runtime.validator` imports in
     `src/landseg/` and introduce `tests/unit/test_architecture_guards.py`
     (superseding `test_boundaries.py` and `test_lazy_imports.py`).
   - **Phase 3**: Consolidate single-surface package suites (`test_core.py`,
     `test_configs.py`, `test_runtime.py`, `test_artifacts.py`,
     `test_knowledge.py`, `test_visual.py`, `test_study.py`, `test_mlops.py`,
     `test_execution.py`, `test_adapters.py`), verifying behavioral parity before
     retiring legacy per-file test directories.

2. **PR 2 — Layered Engine Suites, Integration Hardening & Acceptance (Phases 4–5)**:
   - **Phase 4**: Consolidate `tests/unit/models/` (9 -> 3 files, micro tensors),
     `tests/unit/session/` (39 -> 3 files), and `tests/unit/geopipe/`
     (38 -> 5 files) while preserving 100% of mathematical and domain invariants.
   - **Phase 5**: Enforce top-level facade imports in `tests/integration/`, add
     `test_diagnose_overfit.py` and `test_preflight_blocking.py`, tighten
     `test_architecture_guards.py` across 100% of `tests/`, add
     `.github/workflows/ci-tests.yaml`, synchronize `docs/repo_conventions.md`
     and `docs/project_structure.md` (EN/FR), and promote `ADR-0073` to
     `Accepted — Implemented`.

---

## 5. Consequences & Trade-Offs

### Positive
* Eliminates test-to-file coupling so internal refactoring inside any package
  no longer breaks test imports or requires mocking private methods.
* Cuts unit test collection and execution latency dramatically by removing eager
  `torch`/`rasterio` imports, 32.8s session setup overhead, and `256×256` model
  construction in unit tests.
* Prevents workspace pollution (`experiment/input/` remains untouched during
  test runs) and enforces architectural boundaries automatically via AST checks.

### Trade-Offs & Neutral Notes
* Consolidating `geopipe`, `models`, and `session` tests behind public/subsystem
  surfaces requires updating any subsystem `__init__.py` exports that are
  currently narrower than `docs/ARCHITECTURE.md` Section 4 specifies (such as
  `landseg.models` exporting `core`, `backbones`, and `frames` alongside
  `build_multihead_unet`).
* Phased migration means legacy subpackage directories remain temporarily
  alongside `test_architecture_guards.py` until Phases 3 and 4 complete their
  behavioral migration.

---

## 6. Alternatives Considered

* **Retain the 141-file mirroring layout of ADR-0049 and patch slow fixtures
  only**: Rejected because file-mirroring directly violates
  `docs/ARCHITECTURE.md` Section 6 TDD Rule 1 and Rule 3, preserving brittle
  white-box coupling across refactors.
* **Place PyTorch/model test stubs inside `src/landseg/testing/`**: Rejected
  because `src/landseg/testing/` ships in the production wheel and should remain
  focused on synthetic geospatial raster generators (`tiff`, `pre_harmonize`,
  `pre_mosaic`); test-only protocol stubs belong in `tests/fixtures/`.
* **Big-bang deletion of all legacy tests before writing boundary suites**:
  Rejected because dropping regression protection mid-migration risks silent
  coverage regressions in pure math, loss primitives, and spatial partition
  invariants.
