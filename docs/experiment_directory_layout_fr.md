# Structure et Arborescence du Répertoire des Expériences et Artefacts

Ce document définit la structure canonique de répertoires du système de fichiers pour
les jeux de données d'entrée, les artefacts de pipeline et les résultats d'exécution
de session sous un répertoire racine d'expérience (`<exp_root>`).

> [!NOTE]
> **Avis relatif à la génération de données** : Le dépôt ne contient **pas** de jeux de
données géospatiales réels ni d'imagerie satellite propriétaire. Pour alimenter
un environnement de test local avec un ensemble complet de fichiers GeoTIFF synthétiques, exécutez :
> ```bash
> python scripts/generate_dummy_data.py
> ```
> Ce script utilise la fabrique centrale `dummy_geotiff_factory` pour générer l'arborescence
de données factices illustrée dans le dossier `input/` ci-dessous. L'exécution des pipelines
du projet sur cette arborescence d'entrée alimente les sous-répertoires d'artefacts (`artifacts/`),
de sessions (`sessions/`) et de prédictions (`predictions/`) correspondants.

> [!NOTE]
> **Topologies Cloud Découplées ([ADR-0067](ADRs/ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md))** :
> L'arborescence à racine unique `<exp_root>` illustrée ci-dessous sert de préréglage
> de commodité auxiliaire pour la recherche locale sur station de travail. Dans les
> déploiements d'entreprise et sur le cloud (tels que les volumes Databricks Unity Catalog),
> les étapes de pipeline fonctionnent avec une I/O entièrement découplée : chaque étape
> consomme un répertoire `upstream_dpath` explicite et écrit dans un répertoire `output_dpath`
> explicite sur des volumes de stockage autonomes.

> [!TIP]
> **Découplage et Isolement des Pipelines** :
> - **`data-harmonize` (ETL)** : Lit les fichiers GeoTIFF non harmonisés depuis `input/raw_data/`
> et produit des rasters virtuels réprojetés dans `artifacts/harmonized_data/`.
> - **Pipelines en aval (`data-ingest`, `data-prepare`, `model-train`)** : Consomment
> les GeoTIFF pré-alignés issus de `input/raw_data/` ou les sorties VRT harmonisées de `artifacts/harmonized_data/`.
> - **Isolement** : L'exécution de `data-harmonize` n'écrase **ni** n'interfère
> avec `input/raw_data/`, ce qui permet d'exécuter et de tester chaque pipeline de manière
> indépendante sans couplage séquentiel strict.

```text
<exp_root>/                                      # Par défaut : ./experiment/
│
├── input/                                       # Généré par scripts/generate_dummy_data.py
│   │
│   ├── raw_data/                                # Entrées rasters brutes et manifestes (ETL)
│   │   ├── manifest.json                        # Manifeste central du jeu de données (JSON)
│   │   ├── manifest.yaml                        # Manifeste central du jeu de données (YAML)
│   │   ├── _hash.json                           # Empreinte de hachage des entrées
│   │   ├── sample_sentinel2.tif                 # Composite factice Sentinel-2 à 10 bandes uint16 (EPSG:32618)
│   │   ├── sample_dem.tif                       # Raster d'élévation MNA factice à 1 bande float32 (EPSG:32618)
│   │   ├── sample_landcover.tif                 # Masque d'étiquette de couverture du sol (EPSG:32618)
│   │   ├── sample_leadspc.tif                   # Masque d'étiquette des essences forestières (EPSG:32618)
│   │   ├── sample_domain_1.tif                  # Carte de contexte de domaine catégoriel
│   │   └── sample_domain_2.tif                  # Seconde carte de contexte de domaine catégoriel
│   │
│   ├── reference_raster/                        # Rasters de référence d'étendue spatiale et AOI
│   │   ├── sample_extent.tif                    # Raster de référence d'étendue (EPSG:3161)
│   │   └── sample_test_aoi.tif                  # Raster AOI de test (EPSG:3161)
│   │
│   └── utm_rasters/                             # Rasters cross-UTM pour tests de l'utilitaire de mosaïque
│       ├── image_17n.tif                        # Raster de caractéristiques en zone UTM 17N (EPSG:32617)
│       ├── image_18n.tif                        # Raster de caractéristiques en zone UTM 18N (EPSG:32618)
│       ├── label_17n.tif                        # Raster d'étiquettes en zone UTM 17N (EPSG:32617)
│       └── label_18n.tif                        # Raster d'étiquettes en zone UTM 18N (EPSG:32618)
│
├── artifacts/                                   # Généré par l'exécution des pipelines
│   │
│   ├── world_grids/                             # Produit par le pipeline 'world-grid'
│   │   ├── grid_row_<srow>_<orow>_col_<scol>_<ocol>.json
│   │   ├── grid_row_<srow>_<orow>_col_<scol>_<ocol>.geojson
│   │   └── grid_report.json                     # Rapport de synthèse d'exécution du quadrillage mondial
│   │
│   ├── harmonized_data/                         # Produit par le pipeline 'data-harmonize'
│   │   ├── harmonization_runs.json              # Registre cumulatif d'harmonisation
│   │   └── run_0001/                            # Répertoire d'exécution ETL sérialisé
│   │       ├── harmonized_<name>.vrt            # Raster virtuel source unique réprojeté
│   │       ├── harmonized_features_STACKED.vrt  # Raster virtuel composite de caractéristiques empilé
│   │       ├── harmonized_labels_STACKED.vrt    # Raster virtuel composite d'étiquettes empilé
│   │       ├── valid_pixel_mask.vrt             # Raster virtuel de masque de pixels valides booléen à 1 bande
│   │       ├── harmonize_report.json            # Rapport de synthèse d'exécution de l'harmonisation
│   │       └── config.json                      # Enregistrement de configuration de l'harmonisation
│   │
│   ├── ingested_data/                           # Produit par le pipeline 'data-ingest'
│   │   ├── ingestion_runs.json                  # Registre cumulatif d'ingestion
│   │   ├── block_windows.json                   # Manifestes d'index des fenêtres spatiales
│   │   ├── run_0001/                            # Répertoire de lot sérialisé
│   │   │   ├── ingest_report.json               # Rapport de synthèse d'ingestion
│   │   │   ├── collisions.json                  # Registre des collisions entre lots
│   │   │   └── config.json                      # Enregistrement de configuration
│   │   ├── domain_knowledge/                    # Bassin de connaissances de domaine
│   │   │   ├── <domain_name>.json
│   │   │   └── <domain_name>_tiles_<gid>.npz
│   │   └── data_blocks/                         # Bassin canonique de blocs de données
│   │       ├── blocks/                          # Tableaux bruts non normalisés
│   │       ├── catalog.json                     # Catalogue cumulatif et traçabilité
│   │       └── schema.json                      # Schéma structurel et block_identity
│   │
│   ├── prepared_data/                           # Produit par le pipeline 'data-prepare'
│   │   ├── train_blocks/                        # Bloc de tableaux d'entraînement préparés
│   │   ├── val_blocks/                          # Bloc de tableaux de validation préparés
│   │   ├── test_blocks/                         # Bloc de tableaux de test préparés
│   │   ├── block_splits_source.json
│   │   ├── block_splits_summary.json
│   │   ├── block_splits_prepared.json
│   │   ├── label_stats.json
│   │   ├── image_stats.json
│   │   ├── schema.json
│   │   ├── prep_report.json                     # Rapport de synthèse d'exécution de la préparation
│   │   └── config.json                          # Enregistrement de configuration de la préparation
│   │
│   ├── catalog/                                 # Produit par le workflow 'study-baseline' (ADR-0071, ADR-0072)
│   │   ├── entries/
│   │   │   └── <entry_id>.json                  # Entrée immuable BaselineCatalogEntry (`baseline_catalog_entry/v0.2.0`)
│   │   └── index.json                           # Index récapitulatif reconstructible (`baseline_catalog_index/v0.1.0`)
│   │
│   └── sweeps/                                  # Produit par 'study-sweep' / 'study-analysis' (ADR-0072)
│       └── <study_name>/
│           ├── sweep_summary.json               # Enveloppe autonome SweepSummary (`sweep_summary/v0.1.0`)
│           └── trials.csv                       # Tableau récapitulatif classé des essais Optuna
│
├── sessions/                                    # Produit par 'model-train' / 'model-evaluate' / 'diagnose-overfit'
│   ├── optuna.db                                # Base SQLite Optuna locale optionnelle pour 'study-sweep'
│   ├── overfit_test/                            # Répertoire de diagnostic optionnel ('diagnose-overfit')
│   └── run_0001/                                # Répertoire de session sérialisé (alloué explicitement)
│       ├── checkpoints/
│       │   ├── status.json                      # CheckpointCatalog (`checkpoint_catalog/v0.1.0`, `last_phase_best`)
│       │   ├── <name>_best.pt                   # Poids des meilleurs points de contrôle du modèle
│       │   └── <name>_last.pt                   # Poids des derniers points de contrôle par époque
│       ├── logs/                                # Journaux d'exécution de la session d'entraînement
│       ├── plots/                               # `training_curves.png` et graphiques d'évaluation
│       ├── previews/                            # Aperçus par tête `<head>_preview.png`
│       ├── config.json                          # Configuration d'exécution entièrement résolue
│       ├── evaluation.json                      # JSON de métriques d'évaluation (si session d'évaluation)
│       ├── run_record.json                      # Provenance et statut terminal RunRecord (`run_record/v0.1.0`)
│       ├── summary.json                         # JSON de métriques globales de la session
│       └── step_results.json                    # JSON de suivi des pertes et métriques par étape
│
├── predictions/                                 # Produit par le pipeline 'model-predict' (ADR-0074)
│   └── run_0001/                                # Répertoire PredictionPaths scoped par exécution
│       ├── config.json                          # Configuration résolue de prédiction
│       ├── predict.log                          # Journal d'exécution de prédiction
│       ├── prediction_record.json               # Enveloppe (`prediction_record/v0.1.0`) + empreintes SHA-256
│       ├── <head>_class.tif                     # Raster GeoTIFF uint8 tuilé des classes (1-based par défaut)
│       ├── <head>_confidence.tif                # GeoTIFF optionnel float32 de confiance max-softmax
│       ├── <head>_entropy.tif                   # GeoTIFF optionnel float32 d'entropie normalisée
│       └── previews/
│           └── <head>_preview.png               # Aperçu PNG RVB sous-échantillonné optionnel
│
└── preflight/                                   # Produit par la validation 'command=preflight'
    └── preflight_report_<uid>.json              # Rapport JSON de diagnostic de préparation

* Remarque : Les artefacts de grille et de domaine sont stockés sous forme
  d'enveloppes JSON uniques et autonomes (voir ADR-0063).
```
