# ADR-0074: Geospatial Tiled Inference and Raster Prediction Pipeline

**Status:** Accepted — Implemented<br>
**Date:** 2026-12-20<br>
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

`landseg` previously covered raw raster ETL, training, evaluation,
baseline studies, baseline-anchored sweeps, and Unity Catalog pyfunc
registration, but stopped at patch-level logits and prepared `.npz`
blocks. It had no geospatial inference pipeline to score arbitrary
georeferenced Area-of-Interest (AOI) rasters and export GeoTIFF maps.

Closing the "GeoTIFF In → GeoTIFF Out" loop addressed five gaps while
preserving the repository's 5-tier dependency DAG:

* **Missing inference entrypoint:** No `model-predict` command, config
  schema, preflight suite, recipe, API configurator, or notebook existed
  for scoring standalone rasters outside prepared splits.
* **Patch-border seam artifacts:** Disjoint patch inference produced
  visible tile-edge discontinuities where receptive fields lacked
  context; production mapping required overlapping sliding-window
  blending in `float32` logit space.
* **Training–inference parity:** Scoring raw or harmonized GeoTIFFs
  required matching training band ordering, per-band z-score
  statistics, and nodata handling. Existing `pyfunc_model_meta/v0.1.0`
  bundles did not embed normalization stats or class names for
  self-contained serving.
* **Memory bounds & cloud write safety:** Regional rasters cannot be
  materialized wholly as multi-head `float32` logits in RAM, and direct
  random-seek GeoTIFF writes risk corruption on cloud FUSE mounts such
  as Databricks Unity Catalog Volumes ([ADR-0068](ADR-0068-cloud-raster-io-and-execution-hardening.md)).
* **Strict package isolation:** Peer engines (`geopipe`, `models`,
  `session`) remain isolated — raster I/O belongs in `geopipe`, tiled
  tensor inference in `session`, serving metadata in `mlops`, path
  handles in `artifacts`, and orchestration in `execution`.

---

## 2. Decision & Governing Invariants

We added a first-class **`model-predict`** pipeline and API/CLI
surface across `configs`, `artifacts`, `geopipe`, `session`, `study`,
`mlops`, `visual`, `execution`, `adapters`, and `notebooks`.

```mermaid
flowchart TD
    IN["Input GeoTIFFs + Optional Valid Mask"]
    MOD["Model & Stats Resolution<br>(Checkpoint | Baseline Catalog | MLflow URI)"]
    PRE["Preflight Validation"]
    READ["Tiled Window Read & Normalize"]
    INF["Overlap-Blended Strip Inference"]
    WRITE["Scratch-Staged GeoTIFF Export"]
    REC["Prediction Run Record & Previews"]

    IN --> PRE
    MOD --> PRE
    PRE --> READ --> INF --> WRITE --> REC
```

Execution is governed by six invariants:

### Invariant 1: Spatial Fidelity & Nodata Preservation
Output GeoTIFFs preserve the exact CRS, affine transform, and spatial
dimensions of the input raster. Pixels marked invalid by source nodata,
non-finite checks, or an optional aligned validity mask are written as
nodata on class maps (`uint8`) and `NaN` on uncertainty maps (`float32`).

### Invariant 2: Training–Inference Normalization Parity
Input bands are matched by name (or explicit `band_order` override) and
normalized through a single shared per-band z-score kernel reused by
both `data-prepare` and `model-predict`, eliminating train/serve skew.

### Invariant 3: Seamless Overlap-Tile Blending
Sliding windows overlap by a configurable margin and blend logits in
`float32` rolling row strips using selectable spatial kernels (`hann`,
`cosine`, or `center_crop`), keeping memory bounded to active strips.

### Invariant 4: Three-Source Model Resolution
`model-predict` resolves a model, band map, normalization stats, and
head schema from any of three sources: a local checkpoint with
`PreparedSchema`, a cataloged `BaselineCatalog` entry, or a
self-contained MLflow / Unity Catalog `LandsegPyfuncModel` URI.

### Invariant 5: Artifact Ownership & Cloud FUSE Safety
Prediction run directories, logs, rasters, previews, and records are
owned exclusively by side-effect-free `artifacts.PredictionPaths`
handles under `<exp_root>/predictions/run_XXXX/` (keeping
`<exp_root>/results/` strictly `SessionPaths`-scoped). GeoTIFFs are
staged in local scratch before sequential publication alongside a
single-file `prediction_record/v0.1.0` envelope ([ADR-0063](ADR-0063-single-file-artifact-envelopes-and-schema-standardization.md),
[ADR-0070](ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md)).

### Invariant 6: Strict 5-Tier Package Isolation
`geopipe` remains free of `torch`, `session` remains free of
`rasterio`, `artifacts` owns all path construction, and `execution`
composes the domain packages without boundary waivers.

---

## 3. Scope of Changes

* **`_constants` & `configs`**: Registered `model-predict`, added
  `PredictionConfig` with Hydra defaults and parse-time validation, and
  intentionally omitted domain conditioning inputs for simpler
  ergonomics (deferred to a follow-up ADR).
* **`artifacts`**: Added run-scoped `PredictionPaths` under
  `<exp_root>/predictions/run_XXXX/` (keeping `<exp_root>/results/`
  strictly `SessionPaths`-scoped), the `prediction_record/v0.1.0`
  envelope, shared path-token validation, and guard confinement for
  `prediction_record.json`.
* **`geopipe`**: Extracted shared per-band z-score normalization reused
  by preparation and inference; added tiled raster window streaming,
  raster alignment checks, overview downsampling, scratch-staged tiled
  GeoTIFF writing, and schema-only inference `DataSpecs` assembly
  (zero `torch` imports).
* **`session`**: Added strip-bounded, overlap-blended tiled inference
  (`session.inference`) emitting per-head class maps (1-based default,
  0-based optional) and optional confidence and normalized entropy maps
  in bounded memory (zero `rasterio` imports).
* **`study` & `mlops`**: Unified baseline representative-run resolution
  on `BaselineCatalog`, evolved `pyfunc_model_meta` to `v0.2.0`
  (embedding optional `image_stats` and `class_names` while preserving
  `v0.1.0` read compatibility), and added MLflow / Unity Catalog URI
  inference bundle loading.
* **`visual`, `execution`, `adapters`, `configs/`, & `notebooks/`**:
  Added class-map PNG preview export, `ModelPrediction` pipeline,
  `model-predict` preflight checks, `ModelPredictConfigurator`,
  `configs/model_predict.yaml`, and `notebooks/04_model_predict.ipynb`.
* **`runtime` & `adapters` logging hygiene**: Routed default
  `runtime.Logger` and `adapters.api.run` logs to the OS temporary
  directory, closed API log handlers on exit, and guarded `Logger`
  parent directory creation behind `enable_file_log` to eliminate stray
  `<cwd>/logs/` and `<cwd>/api.log` artifacts.
* **Tests & documentation**: Added unit and end-to-end integration
  suites covering all three model sources, overlap blending,
  transformer `pos_embed` interpolation, and preflight rejections;
  synchronized EN/FR READMEs, `docs/ARCHITECTURE.md`, directory layout,
  project structure, workflow chart, preflight guide, and notebook
  catalog.

---

## 4. Consequences & Trade-Offs

### Positive
* Completes the operational "GeoTIFF In → GeoTIFF Out" lifecycle across
  local workstations and Databricks Unity Catalog Volumes.
* Sharing normalization logic and bundling `image_stats` in MLflow
  metadata eliminates silent train/serve skew.
* Row-strip accumulation and local scratch staging enable bounded-RAM,
  cloud-safe inference on large regional rasters.

### Trade-Offs & Neutral Notes
* Overlapping sliding windows increase forward passes relative to
  disjoint tiling; users trade throughput for seam smoothness via
  `overlap` and `blend_mode`.
* Embedding serving statistics bumped `pyfunc_model_meta` to `v0.2.0`;
  `v0.1.0` bundles remain readable with `PreparedSchema` fallback.
* Spatially tiled domain conditioning (`concat` / `ids_domain` /
  `vec_domain`) is deferred to a follow-up ADR and rejected explicitly
  at runtime when requested.

---

## 5. Alternatives Considered

* **Round-tripping inference rasters through `data-ingest` and
  `data-prepare` `.npz` blocks**: Rejected due to unnecessary split,
  label, and intermediate storage overhead.
* **Placing GeoTIFF I/O inside `session` or `mlops`**: Rejected to keep
  tensor execution and registry packaging isolated from `rasterio` and
  projection handling.
* **Buffering full-raster `float32` multi-head logits in RAM**:
  Rejected because memory scales poorly with class count and regional
  extent, risking OOM failures on standard compute nodes.
