# Landseg Interactive Notebooks

[English](README.md) | [Français](README_fr.md)

This directory contains production-ready interactive Jupyter notebooks
designed for multi-environment execution across Databricks cloud clusters
and local developer sandboxes.

---

## Supported Use Cases

Workflows in this repository are architected around three explicit
execution tiers (see
[ADR-0066](../docs/ADRs/ADR-0066-production-notebook-architecture-and-databricks-integration.md)):

```text
+--------------------------------------------------------------------------------+
| Tier 1: Production Automated Pipeline (Headless Engine)                        |
| - Primary: CLI execution with YAML recipes (`landseg --config recipe.yaml`)    |
| - Secondary: Automated Databricks Workflows / DABs invoking notebooks          |
+--------------------------------------------------------------------------------+
                                       |
                                       v
+--------------------------------------------------------------------------------+
| Tier 2: Interactive Researcher Exploration (Databricks Workspaces)             |
| - Target Audience: Geospatial researchers, data scientists, domain colleagues  |
| - Environment: Databricks cluster with wheel pre-installed via init script     |
| - UX: Interactive widgets (`NotebookWidgets`), live telemetry, UC registration |
+--------------------------------------------------------------------------------+
                                       |
                                       v
+--------------------------------------------------------------------------------+
| Tier 3: Local Developer Sandbox (VS Code / Local Workstation)                  |
| - Target Audience: Core framework developers & CI verification                 |
| - Environment: Local `.venv` with `pip install -e ".[dev]"`                    |
| - UX: Headless fallback for widgets, fast feedback loop, full test coverage    |
+--------------------------------------------------------------------------------+
```

### 1. Tier 1: Production Automated Compute (Headless)
- **Primary Interface**: Headless terminal CLI (`landseg.adapters.cli`) driven
  by Hydra/YAML configuration recipes.
- **Scheduled Notebook Execution**: When deployed in Databricks Workflows or
  Databricks Asset Bundles (DABs), the notebooks run end-to-end headlessly.
  Task parameters passed via Databricks Jobs are automatically captured by
  `landseg.runtime.NotebookWidgets`.

### 2. Tier 2: Interactive Researcher Exploration (Databricks)
- **Target Audience**: Data scientists and domain colleagues exploring data,
  tuning hyperparameter sweeps, or analyzing predictions.
- **Zero-Boilerplate Setup**: Compute clusters must have the `landseg` wheel
  pre-installed (via cluster init scripts or cluster libraries). Notebooks
  require **no in-notebook `%pip install` commands**.
- **Interactive UX**: Users adjust parameters using native Databricks UI widgets
  (dropdowns, integer sliders, checkboxes), inspect in-cell loss/mIoU curves,
  and publish validated models directly to the Unity Catalog Model Registry.

### 3. Tier 3: Local Developer Sandbox (VS Code)
- **Target Audience**: Core library developers creating new features or
  fixing bugs.
- **Environment**: Local repository checkout inside the project's virtual
  environment (`.venv`) with `pip install -e ".[dev]"`.
- **Headless Fallback**: `NotebookWidgets` operates silently without requiring
  `ipywidgets` or GUI dependencies, falling back to typed defaults for seamless
  local execution and CI testing.

---

## Notebook Catalog

| Notebook | Purpose | Key Capabilities |
| :--- | :--- | :--- |
| [`00_dataset_manifest.ipynb`](00_dataset_manifest.ipynb) | Raw data manifest construction | Fluent `DatasetManifestBuilder` API, fail-fast raster contract validation, single-document YAML/JSON export. |
| [`00_raster_mosaic.ipynb`](00_raster_mosaic.ipynb) | Multi-tile / cross-UTM mosaicking | GDAL Virtual Raster (`.vrt`) assembly without pixel duplication, cross-projection warping into `EPSG:3161`. |
| [`01_data_preparation.ipynb`](01_data_preparation.ipynb) | End-to-end data preparation | Spatial world grid generation, data harmonization ETL, multi-batch ingestion, feature channel selection, and splitting. |
| [`02_model_train.ipynb`](02_model_train.ipynb) | Single-run model training | `TrainingSessionConfigurator`, explicit `seed`/`deterministic` controls, in-cell telemetry, qualitative segmentation previews, interruption safety, and `RunRecord` inspection. |
| [`03_study_baseline.ipynb`](03_study_baseline.ipynb) | Reproducible multi-seed baselines & candidate promotion | `StudyBaselineConfigurator`, multi-seed execution, optional sweep candidate promotion (`source_sweep_study`), strict held-out test evaluation, append-only `BaselineCatalog` (`v0.2.0`) archival, and gated Unity Catalog publication. |
| [`03_study_sweep.ipynb`](03_study_sweep.ipynb) | Baseline-anchored hyperparameter study sweeps | `StudySweepConfigurator` (`from_baseline_entry`) backed by Optuna, two-tiered storage (driver `/tmp/` vs Unity Catalog Volumes), and relocatable `SweepSummary` (`v0.1.0`) persistence. |
| [`04_model_predict.ipynb`](04_model_predict.ipynb) | Tiled geospatial GeoTIFF inference | `ModelPredictConfigurator`, 3-source model resolution (`mlflow`, `baseline`, `checkpoint`), overlap-blended tiled inference, optional confidence/entropy/preview sidecars, and `prediction_record/v0.1.0` inspection. |

---

## Prerequisites & Compute Configuration

### Databricks Compute Cluster
- **Databricks Runtime**: 15.x+ (Python 3.12+ recommended).
- **GPU Node**: Single-node or multi-node with NVIDIA GPU (T4, A10G, or A100)
  for training and sweeps.
- **Init Script**: Cluster init script or cluster-scoped library installing the
  latest `landseg-*.whl` package:
  ```bash
  pip install /Volumes/<catalog>/<schema>/<volume>/wheels/landseg-0.2.1-py3-none-any.whl
  ```

### Local Development
- Python 3.12 virtual environment at the project root:
  ```bash
  uv venv .venv --python 3.12
  uv pip install -e ".[dev]"
  ```

---

## Reference Databricks Workflow (Multi-Task Job)

When orchestrating these notebooks in an enterprise Databricks Workflow,
tasks can be chained in sequence with parameter forwarding:

```mermaid
flowchart LR
    T1["00_dataset_manifest<br><i>Compile Manifest</i>"]
    T2["00_raster_mosaic<br><i>VRT Assembly</i>"]
    T3["01_data_ingestion<br><i>Tiling & Ingestion</i>"]
    T4["01_data_preparation<br><i>Schemes & Splits</i>"]
    T5["02_model_train<br><i>Single-Seed Train</i>"]
    T6["03a_study_baseline<br><i>Anchor Baseline</i>"]
    T7["03b_study_sweep<br><i>Anchored Sweep</i>"]
    T8["03c_study_baseline_promote<br><i>Promote & Publish</i>"]

    T1 --> T2 --> T3 --> T4 --> T5
    T4 --> T6 --> T7 --> T8
```

Example Databricks Workflow task configuration snippet:

```yaml
tasks:
  - task_key: 00_dataset_manifest
    notebook_task:
      notebook_path: notebooks/00_dataset_manifest.ipynb
      base_parameters:
        exp_root: "/Volumes/main/landcover/experiments/exp_01"

  - task_key: 00_raster_mosaic
    depends_on:
      - task_key: 00_dataset_manifest
    notebook_task:
      notebook_path: notebooks/00_raster_mosaic.ipynb

  - task_key: 01_data_ingestion
    depends_on:
      - task_key: 00_raster_mosaic
    notebook_task:
      notebook_path: notebooks/01_data_ingestion.ipynb
      base_parameters:
        01_exp_root: "/Volumes/main/landcover/experiments/exp_01"
        02_use_dummy_data: "false"
        03_reference_raster: "/Volumes/main/landcover/experiments/exp_01/input/reference_raster/extent.tif"
        04_raw_manifest: "/Volumes/main/landcover/experiments/exp_01/input/raw_data/manifest.json"
        11_tile_size: "256"
        12_tile_stride: "128"

  - task_key: 01_data_preparation
    depends_on:
      - task_key: 01_data_ingestion
    notebook_task:
      notebook_path: notebooks/01_data_preparation.ipynb
      base_parameters:
        01_ingest_root: "/Volumes/main/landcover/experiments/exp_01/artifacts/ingested_data"
        02_prep_output: "/Volumes/main/landcover/experiments/exp_01/artifacts/prepared_data"
        12_val_ratio: "0.2"

  - task_key: 02_model_train
    depends_on:
      - task_key: 01_data_preparation
    notebook_task:
      notebook_path: notebooks/02_model_train.ipynb
      base_parameters:
        prepare_dpath: "/Volumes/main/landcover/experiments/exp_01/artifacts/prepared_data"
        output_root: "/Volumes/main/landcover/experiments/exp_01/sessions"
        batch_size: "16"
        patch_size: "128"
        max_epochs: "5"
        seed: "42"
        deterministic: "false"

  - task_key: 03a_study_baseline
    depends_on:
      - task_key: 01_data_preparation
    notebook_task:
      notebook_path: notebooks/03_study_baseline.ipynb
      base_parameters:
        prepare_dpath: "/Volumes/main/landcover/experiments/exp_01/artifacts/prepared_data"
        output_root: "/Volumes/main/landcover/experiments/exp_01"
        baseline_name: "baseline_unet_v1"
        seeds: "42,43,44"
        deterministic: "false"
        comparison_class: "data_baseline"
        register_model: "true"
        catalog: "main"
        schema: "landcover"
        model_name: "landseg_unet"

  - task_key: 03b_study_sweep
    depends_on:
      - task_key: 03a_study_baseline
    notebook_task:
      notebook_path: notebooks/03_study_sweep.ipynb
      base_parameters:
        prepare_dpath: "/Volumes/main/landcover/experiments/exp_01/artifacts/prepared_data"
        output_root: "/Volumes/main/landcover/experiments/exp_01"
        baseline_entry_id: "{{tasks.03a_study_baseline.values.entry_id}}"
        max_epochs: "5"
        seed: "42"

  - task_key: 03c_study_baseline_promote
    depends_on:
      - task_key: 03b_study_sweep
    notebook_task:
      notebook_path: notebooks/03_study_baseline.ipynb
      base_parameters:
        prepare_dpath: "/Volumes/main/landcover/experiments/exp_01/artifacts/prepared_data"
        output_root: "/Volumes/main/landcover/experiments/exp_01"
        baseline_name: "baseline_unet_tuned_v1"
        seeds: "42,43,44"
        comparison_class: "tuning_experiment"
        source_sweep_study: "study_base_test"
        register_model: "true"
        require_improvement: "true"
        catalog: "main"
        schema: "landcover"
        model_name: "landseg_unet"
```
