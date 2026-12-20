# Référence de la suite de tests Landseg

[English](README.md) | [Français](README_fr.md)

La suite de tests applique les frontières architecturales définies dans `docs/ARCHITECTURE.md` et les contrats d'interfaces publiques de l'[ADR-0073](../docs/ADRs/ADR-0073-boundary-contract-test-system-overhaul.md) à travers des gardes statiques, des suites unitaires isolées et des tests d'intégration bout en bout sur données synthétiques.

---

## Commandes d'exécution rapide

```powershell
# 1. Gardes statiques d'architecture, dépendances et règles AST (~5 s)
.\.venv\Scripts\pytest tests/unit/test_00_guards.py -m architecture -q

# 2. Suite unitaire complète (24 suites, incluant la sonde paresseuse PEP 562)
.\.venv\Scripts\pytest tests/unit -q

# 3. Exécution ciblée d'un sous-système ou fichier pendant le développement
.\.venv\Scripts\pytest tests/unit/geopipe -q

# 4. Suite d'intégration (9 workflows multi-étapes sur rasters synthétiques réels)
.\.venv\Scripts\pytest tests/integration -q

# 5. Vérifications Pylint et Pyright (10.00/10 tests et scripts, >= 9.90 src, 0 erreur pyright)
.\.venv\Scripts\pylint tests scripts
.\.venv\Scripts\pylint -j 0 --fail-under=9.9 --fail-on=E src/landseg
.\.venv\Scripts\python -m pyright --pythonpath .\.venv\Scripts\python.exe src tests scripts
```

---

## Couches et référence des suites

### Gardes d'architecture (`architecture` + `unit`)

| Suite | Cible | Comportement vérifié et invariants clés |
| :--- | :--- | :--- |
| [test_00_guards.py](unit/test_00_guards.py) | Tout `src/`, `scripts/`, `notebooks/` et `tests/` | Valide la hiérarchie des dépendances, les imports tiers interdits, les façades à 2 segments dans tous les notebooks et `scripts/`, les exports paresseux PEP 562 (sonde unitaire `slow`), les en-têtes de la Couronne (20 lignes), l'interdiction des alias `np`/`pd`, les docstrings GWT, la limite `< 1 000` lignes, l'absence de `protected-access` / `._` et les frontières d'importation des tests/fixtures. |

### Suites unitaires de frontière de premier niveau (`tests/unit/test_*.py`)

Chaque suite de premier niveau n'importe que les façades publiques à 2 segments (`landseg.<pkg>` ou `landseg.adapters.{api,cli}`).

| Suite | Frontière de paquet | Comportement vérifié et invariants clés |
| :--- | :--- | :--- |
| [test_core.py](unit/test_core.py) | `landseg.core` | Valide les contrats `DataSpecs`, les conteneurs de résultats d'étape/métriques, le suivi des métriques cibles et les protocoles. |
| [test_configs.py](unit/test_configs.py) | `landseg.configs` | Vérifie la composition structurée `RootConfig`, les valeurs par défaut Hydra et les erreurs `ConfigValidationError`. |
| [test_runtime.py](unit/test_runtime.py) | `landseg.runtime` | Contrôle la résolution CPU/CUDA, l'initialisation déterministe des graines, `ParallelExecutor`, la journalisation, les validateurs et les sondes système/git. |
| [test_artifacts.py](unit/test_artifacts.py) | `landseg.artifacts` | Vérifie les gestionnaires de chemins (`ArtifactPaths`, `SessionPaths`, etc.), politiques de cycle de vie, enveloppes JSON/NPZ, empreintes, détection de collisions et points de contrôle. |
| [test_knowledge.py](unit/test_knowledge.py) | `landseg.knowledge` | Valide la résolution taxonomique, les matrices de similarité et la persistance des plongements SentenceTransformer. |
| [test_inference.py](unit/test_inference.py) | `landseg.inference` | Teste les noyaux de pondération, `TiledInferenceEngine`, le runner `TiledInferencer`, `build_inferencer`, l'invariance par lot et la libération des têtes. |
| [test_mlops.py](unit/test_mlops.py) | `landseg.mlops` | Teste `model_meta`, les signatures et l'inférence aller-retour MLflow PyFunc, les URI locaux/Databricks, la synchro Optuna et l'enregistrement filtré au registre. |
| [test_study.py](unit/test_study.py) | `landseg.study` | Vérifie le catalogue `BaselineCatalog` (ajout seul, reprise, comparaison), les sweeps Optuna ancrés, le classement des essais et la promotion de candidats. |
| [test_visual.py](unit/test_visual.py) | `landseg.visual` | Teste en mode sans affichage la colorisation par palettes, courbes d'entraînement, aperçus qualitatifs, matrices de confusion, barres par classe et tracés spatiaux/spectraux. |
| [test_adapters.py](unit/test_adapters.py) | `landseg.adapters` | Teste les configurateurs fluides, le câblage découplé vs racine d'expérience, les façades API programmatiques et la résolution CLI Hydra. |

### Suites unitaires groupées d'exécution (`tests/unit/execution/`)

Regroupées par domaine de commande et poids de dépendances tout en n'important que la façade publique à 2 segments `landseg.execution`.

| Suite | Frontière de paquet | Comportement vérifié et invariants clés |
| :--- | :--- | :--- |
| [test_preflight_etl.py](unit/execution/test_preflight_etl.py) | `landseg.execution` | Vérifie le routage des commandes, les contrôles préalables (*preflight*) et les pipelines ETL atomiques/par lots (`world-grid`, `data-harmonize`, `data-ingest`, `data-prepare`). |
| [test_model_session.py](unit/execution/test_model_session.py) | `landseg.execution` | Vérifie `model-train`, `model-evaluate` et `diagnose-overfit` (validation, amorçage, chargement de points de contrôle et rapports terminaux). |
| [test_study_workflows.py](unit/execution/test_study_workflows.py) | `landseg.execution` | Vérifie l'orchestration de `study-analysis`, `study-baseline` (promotion) et `study-sweep` ainsi que la cohérence des statuts terminaux. |

### Suites unitaires par sous-système (`tests/unit/{geopipe,models,session}/`)

Les suites par sous-système peuvent importer les façades `__init__.py` internes de leur propre paquet en plus des façades à 2 segments des autres paquets.

| Suite | Sous-système | Comportement vérifié et invariants clés |
| :--- | :--- | :--- |
| [test_contracts_core.py](unit/geopipe/test_contracts_core.py) | `landseg.geopipe` | Teste `GridLayout`, `DataBlock`, `DataCatalog`, `DomainTileMap`, la lignée `DataSpec`, les validateurs d'étapes et les loggers de domaine. |
| [test_rasters.py](unit/geopipe/test_rasters.py) | `geopipe.rasters` | Vérifie les contrôles CRS/résolution, intersections/reprojections d'emprises, lectures par fenêtres avec marge/modes de bord, mosaïques VRT, empilement, masques, balises et reprojection. |
| [test_grid_harmonize.py](unit/geopipe/test_grid_harmonize.py) | `geopipe.{grid,harmonize}` | Teste le cycle de vie/cache de la grille monde, `DatasetManifestBuilder` et la normalisation des entrées de manifeste. |
| [test_ingest.py](unit/geopipe/test_ingest.py) | `geopipe.ingest` | Valide les contextes d'ingestion, le mappage raster-grille, l'assemblage de blocs, les dérivations spectrales/topographiques, les politiques de collision (`skip`/`overwrite`/`error`) et les cartes de domaine. |
| [test_prepare.py](unit/geopipe/test_prepare.py) | `geopipe.prepare` | Vérifie le filtrage de vue jeu de données, le partitionnement spatial, la matérialisation/statistiques de blocs, les gestionnaires d'étapes et `build_overfit_dataspec`. |
| [test_core.py](unit/models/test_core.py) | `models.core` | Teste `HeadManager`, les adaptateurs de conditionnement (`FiLM`, `Concat`), `DomainContextRouter` et l'écrêtage numérique de sécurité. |
| [test_backbones.py](unit/models/test_backbones.py) | `models.backbones` | Vérifie les architectures `unet`, `unetpp` et `unetppp` avec goulots `conv`, `hybrid` et `transformer`. |
| [test_frames_factory.py](unit/models/test_frames_factory.py) | `landseg.models` | Teste l'assemblage `MultiHeadUNet`, le réglage d'ajustement de logits, les passes avant/arrière finies et l'équivalence `state_dict`. |
| [test_contracts_data.py](unit/session/test_contracts_data.py) | `session.data` | Vérifie `MultiBlockDataset`, les fonctions *collate*, le cache mémoire et le déterminisme des *dataloaders* et *workers*. |
| [test_engine.py](unit/session/test_engine.py) | `session.engine` | Teste les pertes, contraintes MTL, régulariseurs de cohérence, métriques confusion/GEM, optimiseurs/ordonnanceurs, `BatchEngine`, entraîneur/évaluateur et `EpochRunner`. |
| [test_orchestration.py](unit/session/test_orchestration.py) | `session.orchestration` | Teste `CallbackDispatcher`, `CheckpointCatalog`, `RunRecord`, `ContinuousRunner`, `CurriculumRunner`, l'inférence d'aperçu/filtrage hiérarchique et `build_session_runner`. |

### Suites d'intégration (`tests/integration/test_*.py`)

Toutes les suites d'intégration s'exécutent dans des répertoires `tmp_path` isolés avec des rasters GeoTIFF synthétiques canoniques (`dummy_data_paths`) et un `ParallelExecutor` en processus unique.

| Suite | Workflow / Cycle de vie | Comportement vérifié et invariants clés |
| :--- | :--- | :--- |
| [test_preflight_blocking.py](integration/test_preflight_blocking.py) | Contrôles préalables (*preflight*) | Confirme le blocage (`BLOCKED`) tant que les artefacts amont sont absents, le passage séquentiel à `READY`, le mode strict et l'export JSON. |
| [test_batch_ingest.py](integration/test_batch_ingest.py) | Ingestion par lots et collisions | Valide le rattrapage multi-lots, le ciblage par `harmonization_run`, les dérivations spectrales/topo et l'évitement des doublons d'harmonisation. |
| [test_e2e_intake.py](integration/test_e2e_intake.py) | `world-grid` -> `e2e-intake` | Vérifie que l'admission continue produit les masques VRT harmonisés et le bassin canonique de blocs sur disque. |
| [test_diagnose_overfit.py](integration/test_diagnose_overfit.py) | `diagnose-overfit` | Vérifie la création d'un bloc diagnostique carré, les époques bornées sur CPU, la persistance `overfit_summary.json` et la réutilisation du cache. |
| [test_e2e_experiment.py](integration/test_e2e_experiment.py) | `e2e-experiment` + `model-evaluate` | Exécute l'ETL complet + entraînement UNet CPU + validation `RunRecord`/`CheckpointCatalog`, puis évaluation du point de contrôle. |
| [test_reproducibility.py](integration/test_reproducibility.py) | Déterminisme CPU par graine | Prouve que des graines identiques produisent des `step_results.json` identiques tandis que des graines distinctes divergent (ADR-0071 AC-2). |
| [test_study_baseline.py](integration/test_study_baseline.py) | Cycle `study-baseline` | Exerce l'entraînement/évaluation `'test'` à 3 graines, l'agrégation au catalogue, la réutilisation idempotente et la reprise après panne partielle (AC-5/AC-6). |
| [test_anchored_sweep_promotion.py](integration/test_anchored_sweep_promotion.py) | Promotion `study-sweep` | Vérifie le sweep Optuna ancré, la promotion `FixedTrial` vers une référence et la publication filtrée par amélioration (ADR-0072). |
| [test_mlops_publication.py](integration/test_mlops_publication.py) | Publication MLflow PyFunc | Valide la traçabilité dans le registre MLflow SQLite et l'équivalence d'inférence PyFunc en sous-processus isolé sans `prepared_data` (AC-9). |

---

## Carte des fixtures et générateurs partagés

| Module | Exports / Fixtures clés | Rôle |
| :--- | :--- | :--- |
| [conftest.py](conftest.py) | `tmp_artifact_root`, `deterministic_seed`, `dummy_data_paths`, `dummy_geotiff_factory` | Attribue automatiquement les marqueurs de couche (`architecture`, `unit`, `integration`) et fournit les fixtures racine. |
| [fixtures/configs.py](fixtures/configs.py) | `make_root_config`, `make_unet_backbone_config`, `make_domain_target_config` | Construit paresseusement des schémas minimaux `RootConfig`, UNet et conditionneurs. |
| [fixtures/data.py](fixtures/data.py) | `make_in_memory_dataspecs`, `make_disk_dataspecs` | Génère des `DataSpecs` synthétiques en mémoire ou sur fichiers `.npz`. |
| [fixtures/models.py](fixtures/models.py) | `make_fake_multihead_model` | Fournit un modèle simulé léger conforme à `MultiheadModelLike`. |
| [fixtures/rasters.py](fixtures/rasters.py) | `make_geotiff_factory`, `ensure_session_dummy_data` | Crée des GeoTIFF multispectraux synthétiques et le jeu de données canonique de session. |
| [unit/conftest.py](unit/conftest.py) | `in_memory_dataspecs`, `micro_dataspecs`, `dataspecs`, `micro_disk_dataspecs`, `mock_model`, `runtime_env_stubber`, `dummy_checkpoint_recorder` | Fixtures paresseuses transversales pour données, modèles, bouchons runtime et points de contrôle. |
| [unit/session/conftest.py](unit/session/conftest.py) | `session_config`, `mock_session_paths`, `mock_dataloaders`, `mock_engine_tasks`, `mock_runtime`, `mock_dispatcher`, `mock_evaluator`, `mock_trainer` | Fixtures partagées du moteur et de l'orchestration de session. |
| [integration/conftest.py](integration/conftest.py) | `synchronous_parallel_executor`, `etl_config_factory`, `prepared_dummy_dataset`, `cpu_baseline_config_factory` | Exécute `ParallelExecutor` dans le même processus et assemble les workflows ETL/référence isolés. |

---

## Règles de contribution aux tests

* **Respectez les conventions d'ingénierie** : Appliquez les en-têtes de la Couronne, les imports en 3 catégories, la règle « Un seul ou vertical » avec symétrie locale et les docstrings `Given: / When: / Then:` décrits dans [repo_conventions_fr.md](../docs/repo_conventions_fr.md).
* **Préservez les frontières d'importation** : N'utilisez jamais `# pylint: disable=protected-access` ni d'accès privé `._` dans les tests ; placez les fixtures partagées dans le `conftest.py` approprié (jamais dans `test_*.py`).
* **Gardez les suites modulaires** : Maintenez chaque fichier sous 1 000 lignes et exécutez `pylint`, `pyright` et les suites `pytest` ciblées avant toute validation.
