# ADR-0074: Geospatial Tiled Inference and Raster Prediction Pipeline

**Status:** Proposed<br>
**Date:** 2026-12-15<br>
**Target release:** v0.9.0<br>
**Related:**
[ADR-0062](ADR-0062-centralized-rasters-module-and-io-consolidation.md),
[ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md),
[ADR-0067](ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md),
[ADR-0068](ADR-0068-cloud-raster-io-and-execution-hardening.md),
[ADR-0069](ADR-0069-first-class-module-boundary-hardening-and-subsystem-streamlining.md),
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md),
[ADR-0071](ADR-0071-reproducible-baseline-studies-and-model-catalog.md),
[ADR-0072](ADR-0072-baseline-anchored-sweeps-and-candidate-promotion.md),
[ADR-0073](ADR-0073-boundary-contract-test-system-overhaul.md)<br>

---

## 1. Context & Problem Statement

`landseg` currently provides an end-to-end pipeline from raw geospatial
rasters through ETL (`world-grid` → `data-harmonize` → `data-ingest` →
`data-prepare`), single-run training and evaluation (`model-train`,
`model-evaluate`), multi-seed baseline studies (`study-baseline`),
baseline-anchored hyperparameter sweeps (`study-sweep`), candidate
promotion, and gated Unity Catalog `LandsegPyfuncModel` registration
(`landseg.mlops`). However, the framework stops at patch-level tensor
logits and block-level evaluation metrics: it lacks a production
geospatial inference pipeline capable of applying a trained or promoted
model to arbitrary georeferenced Area-of-Interest (AOI) rasters and
emitting georeferenced GeoTIFF land-cover maps.

Closing the "GeoTIFF In → GeoTIFF Out" loop requires solving five
concrete engineering gaps while preserving the repository's 5-tier
dependency DAG and boundary contracts:

### 1.1. Missing Tiled Geospatial Inference Entry Point
* No `model-predict` command exists in `src/landseg/_constants.py`
  (`COMMANDS`, `SECTION_RECIPES`), `src/landseg/execution/executor.py`,
  `PreflightEngine`, `src/landseg/adapters/api/`, `configs/`, or
  `notebooks/`.
* Existing inference paths are scoped exclusively to prepared `.npz`
  blocks: `model-evaluate` operates on `val`/`test` splits,
  `session.preview.run_preview_inference` operates over contiguous test
  blocks, and `LandsegPyfuncModel.predict` expects pre-normalized 4D
  `(B, C, H, W)` arrays.

### 1.2. Patch-Border Seam Artifacts
* Running non-overlapping patch inference directly over large rasters
  introduces visible grid-edge discontinuities where encoder-decoder
  receptive fields lack spatial context near patch borders.
* Production land-cover mapping requires overlapping sliding-window
  inference with smooth spatial blending in `float32` logit/probability
  space prior to per-head `argmax` class assignment.

### 1.3. Training-vs-Inference Preprocessing Parity
* During `data-prepare`, `landseg.geopipe.prepare.materialize` normalizes
  each raw image band `band_i` using training-split `ImageBandStats`
  (`current_mean` and `std`, substituting invalid pixels with
  `current_mean` so they map to `0.0` and guarding `std == 0.0` to `1.0`).
* Standalone inference against raw or harmonized GeoTIFFs will fail
  silently or produce degraded maps if band ordering
  (`image_band_mapping`), per-band normalization statistics, or nodata
  masking diverge from training time. Additionally, `pyfunc_model_meta/v0.1.0`
  in `src/landseg/mlops/pyfunc.py` does not currently embed `image_stats`
  or `class_names` for self-contained raster serving.

### 1.4. Memory Boundedness & Cloud FUSE Write Safety
* Regional Ontario forest and land-cover rasters exceed safe in-memory
  sizes if materialized wholly as multi-head `float32` logit arrays
  (`(H, W, C_total)`). Accumulation must remain bounded to active tile
  strips.
* Direct random-seek GeoTIFF writes fail or corrupt on cloud FUSE
  mounts (such as Databricks Unity Catalog Volumes); per
  [ADR-0068](ADR-0068-cloud-raster-io-and-execution-hardening.md),
  GeoTIFF outputs must be staged in local scratch storage (`scratch_dir`)
  and written as tiled, compressed, BigTIFF-safe rasters before atomic
  publication.

### 1.5. Strict 5-Tier Package Isolation
* As enforced by `tests/unit/test_00_guards.py`, peer Tier-3 engines
  (`geopipe`, `models`, `session`) must remain strictly isolated:
  `session` must never import `rasterio` or `geopipe`, and `geopipe`
  must never import `torch` or `session`.
* Tiled raster I/O, band alignment, and GeoTIFF writing must therefore
  reside in `geopipe.rasters`, sliding-window tensor inference and
  blending in `session`, model packaging metadata in `mlops`, path
  handles in `artifacts`, and cross-stage composition in `execution`.

---

## 2. Decision & Governing Invariants

We will introduce a first-class **`model-predict`** pipeline and API/CLI
surface across `configs`, `artifacts`, `geopipe.rasters`, `session`,
`mlops`, `execution`, `adapters`, and `notebooks`.

```mermaid
flowchart TD
    IN["Input GeoTIFF(s) + Optional Valid Mask"]
    MOD["Model & Stats Resolution<br>(Checkpoint+Schema | BaselineCatalog | MLflow URI)"]
    PRE["execution.PreflightEngine<br>(Raster readability, band order, CRS, stats, hardware)"]
    READ["geopipe.rasters<br>iter_tiled_windows + normalize_image_window"]
    INF["session.TiledInferenceEngine<br>Batched forward + float32 overlap blending"]
    WRITE["geopipe.rasters.TiledGeoTIFFWriter<br>Scratch-staged tiled BigTIFF per head"]
    REC["artifacts.PredictionPaths<br>prediction_record/v0.1.0 + Optional Preview PNG"]

    IN --> PRE
    MOD --> PRE
    PRE --> READ --> INF --> WRITE --> REC
```

Execution will be governed by six invariants:

### Invariant 1: Spatial Fidelity & Nodata Preservation
* Output GeoTIFFs will preserve the exact CRS, affine transform, pixel
  dimensions `(height, width)`, and spatial alignment of the input
  raster.
* Pixels marked invalid by the input raster nodata value, non-finite
  pixel checks (`~numpy.isfinite`), or an explicit `valid_mask` raster
  will be masked to `nodata` (`255` for `uint8` categorical class maps,
  `NaN` for `float32` confidence and entropy rasters).

### Invariant 2: Training–Inference Normalization Parity
* Input raster bands will be selected and ordered by matching band name
  (`image_band_mapping` from `PreparedSchema` or `pyfunc_model_meta`)
  or explicit `band_order` override.
* Normalization will invoke one shared pure function
  (`normalize_image_window`) reused by both `geopipe.prepare.materialize`
  and `model-predict`, guaranteeing identical `(x - current_mean) / std`
  scaling, invalid-pixel mean substitution, and zero-std guarding.

### Invariant 3: Seamless Overlap-Tile Blending
* Inference will slide a `(patch_size, patch_size)` window across the
  raster using configurable `overlap` (defaulting to half-patch or an
  explicit stride) and accumulate weighted predictions in `float32` space
  using a configurable spatial kernel (`hann` / `cosine` /
  `center_crop`).
* Row-strip accumulation will keep host and device memory bounded to
  `O(active tile strip)` rather than allocating full-raster `float32`
  logit buffers across all heads and classes.

### Invariant 4: Three-Source Model Resolution
* `model-predict` will resolve a `core.MultiheadModelLike` instance
  together with its `band_map`, `image_stats`, and `heads` schema from
  any of three authoritative sources:
  1. **Local checkpoint + prepared dataset**: explicit `checkpoint` path
     paired with `data.preparation.output_dpath` (`PreparedSchema`).
  2. **Cataloged baseline entry**: `baseline_entry_id` resolved through
     `study.BaselineCatalog`, `RunRecord`, and `session.CheckpointCatalog`
     (`.final`), inheriting upstream `PreparedSchema` provenance.
  3. **MLflow / Unity Catalog model URI**: `mlflow_model_uri` loading a
     self-contained `LandsegPyfuncModel` bundle (`pyfunc_model_meta`).

### Invariant 5: Artifact Ownership & Cloud FUSE Safety
* All prediction run directories, GeoTIFF output paths, preview image
  paths, and metadata envelopes will be owned exclusively by a new
  side-effect-free `artifacts.PredictionPaths` handle exposed as
  `ArtifactPaths.predictions` (following
  [ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md)).
* GeoTIFFs will be written tiled (`blockxsize=256`, `blockysize=256`),
  compressed (`DEFLATE` or `LZW`), with `BIGTIFF=IF_SAFER`, through
  local scratch staging (`execution.scratch_dir`) before atomic transfer
  to the destination root.
* Every completed run will persist a single-file
  `prediction_record/v0.1.0` JSON envelope recording input raster
  provenance, model lineage, normalization source, tiling parameters,
  and output GeoTIFF checksums/paths.

### Invariant 6: Strict 5-Tier Package Isolation
* No new cross-tier or peer-engine imports will be introduced:
  `geopipe.rasters` will remain free of `torch`, `session` will remain
  free of `rasterio`, `artifacts` will own all path construction, and
  `execution` will compose `geopipe`, `models`, `session`, `mlops`,
  `study`, and `visual`. All guards in `tests/unit/test_00_guards.py`
  must remain green without waivers.

---

## 3. Target Architecture & Component Design

### 3.1. `_constants` & `configs`
* **Constants (`src/landseg/_constants.py`)**: Register `'model-predict'`
  in `COMMANDS` and `SECTION_RECIPES`.
* **Schema (`src/landseg/configs/schema/session/prediction.py`)**:
  Introduce `PredictionConfig(base.BaseConfigSection)` attached as
  `SessionConfig.prediction`, exposing:
  * *Inputs*: `input_raster: str | None`, `valid_mask: str | None`,
    `band_order: list[str] | None`.
  * *Model resolution*: `model_source: str = 'auto'`, `checkpoint: str | None`,
    `baseline_entry_id: str | None`, `mlflow_model_uri: str | None`,
    `catalog_dpath: str | None`.
  * *Tiling & blending*: `patch_size: int = 256`, `overlap: int = 64`,
    `blend_mode: str = 'hann'` (`'hann'`, `'cosine'`, `'center_crop'`),
    `batch_size: int = 16`, `use_amp: bool = True`.
  * *Outputs*: `heads: list[str] | None` (default all model heads),
    `export_confidence: bool = False`, `export_entropy: bool = False`,
    `export_preview: bool = False`, `output_dpath: str | None`,
    `compress: str = 'deflate'`, `nodata_value: int = 255`.
* **Hydra & Validation**: Add `configs/hydra/session/prediction/default.yaml`
  (or `session/default.yaml` section), wire `case 'model-predict':` in
  `RootConfig.validate()`, and validate constraints at parse time
  (`0 <= overlap < patch_size`, positive `patch_size` and `batch_size`,
  recognized `blend_mode` and `compress`, mutually coherent model
  source fields).

### 3.2. `artifacts`
* **Path handle (`src/landseg/artifacts/paths/prediction.py`)**:
  Introduce `PredictionPaths` wired into `ArtifactPaths.predictions`
  (resolving from `session.prediction.output_dpath` or fallback
  `<exp_root>/results/predictions`) with side-effect-free inspection and
  explicit `allocate_run()` directory allocation:
  ```text
  predictions/
  └── pred_<timestamp>_<uid>/
      ├── prediction_record.json
      ├── <head>_class.tif
      ├── <head>_confidence.tif       (optional)
      ├── <head>_entropy.tif          (optional)
      └── previews/
          └── <head>_preview.png      (optional)
  ```
* **Record envelope**: Define `PREDICTION_RECORD_SCHEMA_ID =
  'prediction_record/v0.1.0'` persisted via `artifacts.Controller`.

### 3.3. `geopipe.rasters`
* **Shared normalization (`normalize_image_window`)**: Extract the
  per-band `(img_band - current_mean) / std` kernel from
  `geopipe.prepare.materialize` into `geopipe.rasters` (or a shared
  `geopipe` contract helper) so training preparation and tiled inference
  execute the exact same normalization math.
* **Window iterator (`iter_tiled_windows`)**: Yield aligned `(row_off,
  col_off, window, valid_mask, normalized_chw)` chunks over an input
  raster with edge padding where raster dimensions are not exact
  multiples of `patch_size - overlap`.
* **Tiled GeoTIFF writer (`TiledGeoTIFFWriter`)**: Context-managed
  writer backed by local scratch staging (`execution.scratch_dir`)
  writing windowed `uint8` class strips and optional `float32`
  confidence/entropy strips with `tiled=True`, `blockxsize=256`,
  `blockysize=256`, `BIGTIFF=IF_SAFER`, embedded GDAL metadata tags
  (`landseg` version, `schema_id`, `baseline_entry_id` / `checkpoint`),
  and class-name band descriptions when available.

### 3.4. `session`
* **Inference engine (`src/landseg/session/inference/`)**: Introduce
  `TiledInferenceEngine` and `build_blend_window(patch_size, overlap,
  blend_mode)` exported cleanly through `landseg.session`:
  * Executes batched `torch.inference_mode()` passes over normalized
    patch tensors using `runtime.resolve_device` and device-aware AMP
    dtype selection (`ADR-0068`).
  * Applies spatial blend weights (`hann`, `cosine`, or `center_crop`)
    to per-head logits/probabilities and maintains row-strip accumulators
    so finalized horizontal strips can be flushed incrementally to
    `TiledGeoTIFFWriter`.
  * Computes per-head predicted class IDs (`argmax`), optional max-softmax
    confidence, and optional normalized Shannon entropy without holding
    the entire raster in GPU or CPU RAM.

### 3.5. `mlops`
* **Self-contained serving metadata (`src/landseg/mlops/pyfunc.py`)**:
  Extend `build_model_meta` and `_validate_model_meta` to support
  `pyfunc_model_meta/v0.2.0` carrying optional `image_stats` (per-band
  `current_mean`/`std`) and `class_names` (per-head class labels), while
  preserving full read compatibility with existing `v0.1.0` bundles.
* **Model URI loader**: Expose a helper through `landseg.mlops` to
  reconstruct the underlying `core.MultiheadModelLike` instance and
  extracted `model_meta` from an MLflow / Unity Catalog model URI for
  `model-predict`.

### 3.6. `execution`, `adapters`, `configs/`, & `notebooks/`
* **Pipeline (`src/landseg/execution/pipelines/model_predict.py`)**:
  Implement `ModelPrediction` registered in `executor.py` under
  `'model-predict'`, orchestrating model/stats resolution, windowed
  raster streaming, strip-bounded tiled inference, scratch-staged
  GeoTIFF writing, `prediction_record.json` persistence, and optional
  headless preview rendering via `landseg.visual`.
* **Preflight checks (`src/landseg/execution/preflight/`)**: Register
  `'model-predict'` in `SUITES` verifying input raster existence and
  CRS/transform readability, band count and `image_band_mapping`
  compatibility, model source and normalization stats availability,
  output directory writability, and compute device readiness.
* **API & Recipe Surfaces**: Add `ModelPredictConfigurator` in
  `src/landseg/adapters/api/configurators/model_predict.py`, add
  `configs/model_predict.yaml`, and add `notebooks/04_model_predict.ipynb`
  supporting Databricks Unity Catalog Volumes and Registry URIs.

---

## 4. Acceptance Criteria

* **AC-1 (Spatial & Nodata Fidelity):** Given a synthetic multi-band
  GeoTIFF with non-zero nodata border pixels and an arbitrary UTM CRS
  and affine transform, `model-predict` produces per-head GeoTIFFs whose
  CRS, transform, width, and height match the input raster exactly, with
  all invalid pixels set to `nodata`.
* **AC-2 (Normalization Parity):** Normalizing an unnormalized raster
  window via `normalize_image_window` with `PreparedSchema.image_stats`
  yields array values bit-compatible (within `float32` tolerance) with
  `geopipe.prepare.materialize` on the identical input tile.
* **AC-3 (Overlap Blending):** With `overlap > 0` and `blend_mode='hann'`,
  spatial boundary seams across adjacent tiles are smoothed relative to
  unblended zero-overlap tiling, and predictions match deterministic
  strip-accumulated outputs regardless of batch size.
* **AC-4 (Three-Source Model Resolution):** `model-predict` resolves
  models equivalently from (1) `checkpoint` + `PreparedSchema`,
  (2) `baseline_entry_id` via `BaselineCatalog`, and (3) an
  `mlflow_model_uri` referencing a `pyfunc_model_meta/v0.2.0` bundle.
* **AC-5 (Strip Memory & Cloud Scratch Staging):** Writing outputs with
  an explicit `execution.scratch_dir` stages GeoTIFFs in local scratch
  prior to destination transfer, emits `prediction_record/v0.1.0`, and
  completes without materializing full-raster `float32` multi-head
  tensors.
* **AC-6 (Preflight Gatekeeping):** Missing input rasters, band-count
  mismatches, missing normalization stats, or invalid overlap settings
  fail fast in `PreflightEngine` before inference starts.
* **AC-7 (Architecture & Quality Gates):** `tests/unit/test_00_guards.py`,
  `pylint`, `pyright`, `tests/unit`, and `tests/integration` pass with
  zero dependency-tier or boundary-wall violations.

---

## 5. Staged Implementation Plan

Implementation will follow the boundary-first TDD rules established in
[ADR-0073](ADR-0073-boundary-contract-test-system-overhaul.md):

1. **Phase 1 — Schemas, Paths & Raster Primitives**:
   Add `'model-predict'` constants, `PredictionConfig`, `PredictionPaths`,
   shared `normalize_image_window`, `iter_tiled_windows`, and
   `TiledGeoTIFFWriter`, verified by boundary unit tests in `tests/unit/`
   and `tests/unit/geopipe/`.
2. **Phase 2 — Sliding-Window Inference & Pyfunc Metadata v0.2.0**:
   Implement `session` overlap-blended tiled inference and optional
   `image_stats`/`class_names` bundling in `mlops.pyfunc`, verified by
   unit tests in `tests/unit/session/` and `tests/unit/test_mlops.py`.
3. **Phase 3 — Pipeline, Preflight, Configurator, Notebook & E2E Tests**:
   Implement `ModelPrediction`, preflight probes, `ModelPredictConfigurator`,
   `configs/model_predict.yaml`, `notebooks/04_model_predict.ipynb`, and
   `tests/integration/test_model_predict.py` on synthetic GeoTIFFs.
4. **Phase 4 — Documentation Sync & ADR Promotion**:
   Update `docs/ARCHITECTURE.md`, `README*.md`,
   `docs/project_structure*.md`, `docs/workflow_chart*.md`, and
   `notebooks/README*.md`, and promote `ADR-0074` to
   `Accepted — Implemented`.

---

## 6. Consequences & Trade-Offs

### Positive
* Completes the operational "GeoTIFF In → GeoTIFF Out" lifecycle across
  local workstations and Databricks Unity Catalog Volumes.
* Reusing a single `normalize_image_window` primitive and `pyfunc_model_meta`
  statistics eliminates silent train/serve skew.
* Row-strip logit accumulation and local scratch GeoTIFF staging enable
  scalable inference on large provincial rasters within bounded memory.

### Trade-Offs & Neutral Notes
* Overlapping sliding windows (`overlap > 0`) increase total patch
  forward passes relative to disjoint tiling; users can trade compute
  time for seam smoothness by tuning `overlap` and `blend_mode`.
* Embedding `image_stats` increases `pyfunc_model_meta` to schema
  `v0.2.0`; backward-compatible reading of `v0.1.0` bundles will be
  maintained (with explicit `PreparedSchema` fallback when stats are
  absent).

---

## 7. Alternatives Considered

* **Run prediction by passing inference rasters through `data-ingest`
  and `data-prepare` `.npz` blocks**: Rejected because inference does
  not require label alignment, split partitioning, or full intermediate
  `.npz` materialization, and writing `.npz` blocks back out to a
  contiguous GeoTIFF adds unnecessary I/O and storage overhead.
* **Place GeoTIFF reading/writing inside `landseg.session` or
  `landseg.mlops`**: Rejected because `session` and `mlops` intentionally
  isolate tensor execution and registry packaging from `rasterio` and
  geospatial projection math (`geopipe.rasters`).
* **Stitch full-raster `(H, W, C)` `float32` logits in RAM prior to
  export**: Rejected because memory scales poorly with multi-head class
  counts and large regional extents, risking out-of-memory failures on
  standard GPU/CPU nodes.
