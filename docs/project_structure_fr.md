## Structure actuelle du projet

Dernière mise à jour: 2026-12-20

Ce document resume l'organisation actuelle du depot et la responsabilite
principale de chaque zone. Il privilegie les frontieres utiles pour ajouter ou
deplacer du code, plutot qu'une liste exhaustive de tous les fichiers.

```text
./
|-- docs/                         Documentation, diagrammes et ADRs
|   |-- ADRs/                     Decisions d'architecture
|   |-- images/                   Images de documentation
|   |-- ARCHITECTURE.md           Frontières des modules de premier niveau et contrats TDD
|   |-- data_preparation_fr.md    Guide de preparation des donnees
|   |-- preflight_readiness_fr.md Guide de validation preliminaire et diagnostics
|   |-- repo_conventions_fr.md    Normes de code, docstrings et règles d'hygiène
|   |-- workflow_chart_fr.md      Diagramme general du workflow
|   `-- project_structure_fr.md   Ce fichier
|
|-- experiment/                   I/O locale ignoree des experiences
|   |-- artifacts/                Grilles, manifestes, catalogues, balayages generes
|   |-- input/                    Entrees locales d'experience
|   |-- predictions/              Sorties d'inference geospatiale tuilee
|   |-- preflight/                Rapports de validation préliminaire exportés
|   `-- sessions/                 Sessions d'entrainement, d'evaluation et de diagnostic
|
|-- knowledge/                    Connaissances écologiques du domaine et plongements
|   |-- ontario_tree_species_profiles.csv
|   |-- ontario_tree_species_grouped_profiles.csv
|   |-- embeddings/               Tenseurs PyTorch et matrices de similarité précalculés
|   `-- README.md
|
|-- notebooks/
|   |-- 00_raster_mosaic.ipynb    Démo d'assemblage de mosaïque raster virtuelle
|   |-- 00_dataset_manifest.ipynb Démo de construction et validation de manifestes
|   |-- 01_data_ingestion.ipynb   Démo de grille mondiale, d'harmonisation et d'ingestion du pool de blocs de données
|   |-- 01_data_preparation.ipynb Démo de préparation des données de session (schémas et partitions)
|   |-- 02_model_train.ipynb      Démo d'entraînement de modèle de bout en bout
|   |-- 03_study_baseline.ipynb   Démo d'étude de référence reproductible multi-graines et catalogue
|   |-- 03_study_sweep.ipynb      Démo de sweep hyperparamétrique Optuna
|   `-- 04_model_predict.ipynb    Démo de prédiction GeoTIFF géospatiale tuilée
|
|-- src/landseg/                  Package Python installable
|   |-- adapters/                 Surfaces d'entree externes
|   |-- artifacts/                Chemins, politiques, payloads et checkpoints
|   |-- configs/                  Configs Hydra YAML et schemas structures
|   |-- core/                     Contrats transversaux et types de resultats
|   |-- execution/                Registre de pipelines et dispatch d'execution
|   |-- geopipe/                  Sous-système rasters, grille, harmonisation, ingestion, préparation
|   |-- inference/                Moteur et runner d'inférence tuilée bornée par bandes
|   |-- knowledge/                Validation de taxonomie, plongements d'espèces, matrices de similarité
|   |-- mlops/                    Stockage cloud volumes, détection d'environnement, registre Unity Catalog
|   |-- models/                   Frames, backbones, têtes, conditionnement, factories
|   |-- runtime/                  Détection matériel, environnement plateforme, concurrence, logger, validateur, widgets interactifs
|   |-- session/                  Construction, orchestration et moteurs runtime
|   |-- study/                    Sweeps et analyse post-exécution
|   |-- testing/                  Générateurs de rasters et jeux de données géospatiaux synthétiques
|   |-- visual/                   Colorisation par palettes, courbes d'entraînement, aperçus de prédiction, diagnostics et grilles spatiales
|   |-- py.typed                  Marqueur d'annotations de type PEP 561
|   |-- _constants.py             Constantes partagées
|   |-- _lazy.py                  Assistant partagé d'imports paresseux PEP 562 (attach)
|   `-- __init__.py
|
|-- configs/                      Recettes modulaires par tâche
|   |-- data_harmonize.yaml       Recette d'harmonisation
|   |-- data_ingest.yaml          Recette d'ingestion
|   |-- data_prepare.yaml         Recette de préparation
|   |-- diagnose_overfit.yaml     Recette de diagnostic de surapprentissage
|   |-- end_to_end/               Recettes de workflows composites
|   |-- model_evaluate.yaml       Recette d'évaluation
|   |-- model_predict.yaml        Recette de prédiction GeoTIFF tuilée
|   |-- model_train.yaml          Recette d'entraînement
|   |-- study_analysis.yaml       Recette d'analyse d'étude
|   |-- study_baseline.yaml       Recette d'étude de référence reproductible et catalogue
|   |-- study_sweep.yaml          Recette de sweep d'étude
|   `-- world_grid.yaml           Recette de grille monde
|
|-- scripts/                      Helper scripts et entry points
|   |-- build_raster_mosaic.py    Utilitaire CLI de mosaïque raster virtuelle multi-tuiles / cross-UTM
|   |-- build_species_embeddings.py Script CLI de génération de plongements d'espèces
|   |-- generate_dummy_data.py    Local dummy dataset generator script
|   `-- run.py                    Bootstrap script for VM/Databricks executions
|
|-- tests/                        Suites de tests unitaires et d'intégration
|   |-- README_fr.md              Index des suites, contrats et fixtures (EN : `README.md`)
|   |-- conftest.py               Hooks racine, marqueurs de couche et fixtures légères
|   |-- fixtures/                 Générateurs canoniques de rasters synthétiques et fixtures de domaine
|   |-- integration/              Suites de pipelines multi-étapes et workflows bout en bout
|   `-- unit/                     Tests unitaires de frontière, gardes d'architecture et sous-systèmes (`execution/`, `geopipe/`, `models/`, `session/`)
|
|-- pyproject.toml                Package metadata and `landseg` console entry point
|-- README.md                     Project overview
`-- CONTRIBUTING.md               Contribution notes
```

### Organisation Du Package

```text
src/landseg/
|-- adapters/
|   |-- api/
|   |   |-- api.py                Facade d'API programmatique
|   |   `-- configurators/        API helpers pour ingest, prepare et train
|   `-- cli/
|       |-- cli.py                Implementation CLI pilotee par Hydra
|       `-- resolver.py           Helpers de resolution de config CLI
|
|-- artifacts/
|   |-- checkpoint.py             Sauvegarde/chargement de checkpoints
|   |-- controller.py             Resolve/build/rebuild selon les politiques
|   |-- ledger.py                 Calcul d'empreintes et detection de collisions
|   |-- paths/                    Poignees de chemins sans effets de bord (`prediction.py`, resolution de session)
|   |-- policy.py                 Regles de cycle de vie des artefacts
|   `-- storage/                  Persistance d'archives séquentielles (npzio) et mise en scène locale (scratch)
|
|-- configs/
|   |-- hydra/
|   |   |-- config.yaml           Point d'entree de composition Hydra
|   |   |-- command/              Configs harmonize, ingest, prepare, train, eval et study
|   |   |-- data/                 Defaults d'harmonisation, d'ingestion et de préparation
|   |   |-- inference/            Defaults d'inférence tuilée en production
|   |   |-- models/               Defaults des architectures modeles
|   |   |-- session/              Configs dataloader, moteur, taches et orchestration
|   |   `-- study/                Defaults d'etude et de sweep
|   `-- schema/
|       |-- base.py               Classes de base et assistants de validation
|       |-- root.py               Schema structure racine
|       |-- data/                 Schemas de config des etapes geospatiales
|       |-- inference/            Schéma de config d'inférence tuilée en production
|       |-- models/               Schemas de config des architectures modeles
|       |-- session/              Schemas de config du runtime de session
|       `-- study/                Schemas de config d'etude et de sweep
|
|-- core/
|   |-- data_specs.py             Contrat runtime de specification des donnees
|   |-- model_protocol.py         Protocole de comportement des modeles
|   `-- session_results.py        Sorties structurees des sessions
|
|-- execution/
|   |-- executor.py               Point d'entree unifie de dispatch des commandes
|   |-- pipelines/                Pipelines d'execution atomiques par etape
|   |   |-- base.py               Gabarit ExecutionPipeline et execution de cycle de vie
|   |   |-- world_grid.py         Pipeline de génération de grille monde
|   |   |-- data_harmonize.py     Pipeline d'harmonisation des données
|   |   |-- data_ingest.py        Pipeline d'ingestion des données
|   |   |-- data_prepare.py       Pipeline de préparation des données
|   |   |-- model_train.py        Pipeline d'entrainement
|   |   |-- model_evaluate.py     Pipeline d'evaluation
|   |   `-- model_predict.py      Pipeline de prédiction GeoTIFF tuilée
|   |-- preflight/                Moteur de diagnostic d'exécution piloté par catalogue
|   |   |-- checks/               Vérifications catégorisées (contrats, système de fichiers, matériel, registre, lignage, modèle, politique)
|   |   |-- catalog.py            Registre déclaratif des suites par cible et ProbeSpec
|   |   |-- context.py            InspectionContext regroupant configuration et chemins
|   |   |-- engine.py             Moteur d'inspection unifié et assertions fail-fast
|   |   |-- reporter.py           Formatage du tableau de bord terminal et export de rapport
|   |   `-- schema.py             Modèles de résultats de sondes et statut de préparation
|   `-- workflows/                Workflows d'orchestration composites multi-etapes
|       |-- batch_ingest.py       Ingestion par lots vers le pool de blocs
|       |-- diagnose_overfit.py   Workflow de diagnostic de surapprentissage
|       |-- e2e_intake.py         Workflow d'ingestion continue (harmonisation + ingestion)
|       |-- e2e_experiment.py     Workflow d'experimentation complete (grille -> modele)
|       |-- study_baseline.py     Workflow d'étude de référence multi-graines et catalogue
|       |-- study_sweep.py        Workflow d'orchestration de sweep Optuna
|       `-- study_analysis.py     Workflow d'analyse des resultats d'etude
|
|-- geopipe/
|   |-- contracts/                Schémas centraux de rapports et de transfert
|   |-- core/                     Abstractions clés, catalogues, coords et grille monde
|   |-- grid/                     Construction, cycle de vie, logger et validateurs de grille
|   |-- harmonize/                Reprojection, compilateur de manifeste, contexte, logger et validateurs
|   |   |-- manifest/             Schéma de manifeste, normaliseur, compilateur
|   |   |-- processor/            Routage de composition, lecteurs de features/labels, processeur
|   |   |-- context.py            Constructeur de contexte amont d'harmonisation
|   |   |-- logger.py             Logger structuré d'étape d'harmonisation
|   |   `-- pipeline.py           Exécuteur d'étape d'harmonisation
|   |-- ingest/                   Cartes de domaine, blocs canoniques, contexte, logger et validateurs
|   |   |-- blocks/               Assemblage de blocs, manifestes et mapping
|   |   |-- domains/              Mapping de raster domaine, PCA et cycle de vie
|   |   |-- context.py            Constructeur de contexte amont d'ingestion
|   |   |-- logger.py             Logger structuré d'étape d'ingestion
|   |   `-- pipeline.py           Exécuteur d'étape d'ingestion
|   |-- prepare/                  Vue en mémoire, partitionnement, écriture et validateurs
|   |   |-- dataset/              Vue de jeu de données en mémoire et sémantique
|   |   |-- partition/            Intégration AOI spatiale, split et scoring
|   |   |-- materialize/          Stats Welford, piles de cibles et écriture
|   |   |-- context.py            Constructeur de contexte amont de préparation
|   |   |-- logger.py             Logger structuré d'étape de préparation
|   |   `-- pipeline.py           Exécuteur d'étape de préparation
|   |-- rasters/                  Sous-système centralisé d'opérations et d'E/S rasters
|   |   |-- _types.py             Types Window, DatasetInfo, Affine et BoundingBox
|   |   |-- geometry.py           Vérification de SCR, résolution et limites de chevauchement
|   |   |-- io.py                 read_raster, read_rasters, read_window, get_info
|   |   |-- mask.py               Génération de masques de pixels valides
|   |   |-- mosaic.py             Assemblage de mosaïques rasters virtuelles
|   |   |-- normalize.py          Noyau partagé de normalisation z-score par bande
|   |   |-- stack.py              Empilement multi-canaux de rasters
|   |   |-- tiling.py             Lecture en fenêtres tuilées avec chevauchement
|   |   |-- vrt.py                Écriture de rasters virtuels et analyse de balises VRT
|   |   |-- warp.py               Reprojection, distorsion et transformations de limites
|   |   `-- writer.py             Écrivain BigTIFF tuilé mis en scène en scratch local
|   |-- diagnostic.py             Constructeur diagnostique de DataSpecs sur bloc unique
|   |-- factory.py                Factory des DataSpecs
|   |-- stages.py                 Exécuteurs publics d'étapes ETL géospatiales
|   `-- validation.py             Façade publique de validation pre-flight et des contrats d'étape
|
|-- inference/
|   |-- blending.py               Noyaux de pondération spatiale (`hann`, `cosine`, `center_crop`)
|   |-- protocols.py              Protocoles structurels `TileWindowLike` et `InferenceConfigShape`
|   |-- runner.py                 Runner générateur `TiledInferencer` et factory
|   `-- tiled.py                  Moteur `TiledInferenceEngine` borné par bandes
|
|-- knowledge/
|   |-- embeddings.py             Tenseurs de plongements Sentence Transformer et matrices de similarité
|   |-- resolver.py               Résolution de répertoire et découverte taxonomique
|   `-- taxonomy.py               Schéma taxonomique et validation des spécifications d'espèces
|
|-- models/
|   |-- backbones/
|   |   |-- base.py               Abstractions de base des backbones
|   |   |-- factory.py            Construction des backbones
|   |   `-- unet/                 Corps et composants UNet, UNet++, UNet+++
|   |-- core/
|   |   |-- conditioner/          Conditionnement par concatenation et FiLM
|   |   |-- config.py             Structures de config modele
|   |   |-- domains.py            Helpers modeles lies aux domaines
|   |   |-- heads.py              Composants de tetes de prediction
|   |   `-- safety.py             Validation et garde-fous des modeles
|   |-- frames/                   Modeles complets assemblant backbones et tetes
|   `-- factory.py                Construction modele de haut niveau
|
|-- runtime/
|   |-- concurrency.py            Dimensionnement du pool de workers et exécution parallèle
|   |-- hardware.py               Détection de périphérique, requêtes mémoire et sondes de capacité
|   |-- interactive.py            Widgets notebook et gestion sécurisée des interruptions d'entraînement
|   |-- logger.py                 Journalisation unifiée et rapports structurés
|   |-- platform.py               Découverte d'environnement cluster, introspection Databricks, lignage git
|   |-- seeding.py                Initialisation déterministe des RNG et workers DataLoader
|   `-- validator.py              Fonctions de validation primitives sans dépendance externe
|
|-- session/
|   |-- contracts/                Protocoles partages de donnees, observateur et phases
|   |-- data/                     Dataset, collation, memoire et construction des dataloaders
|   |-- engine/
|   |   |-- builder.py            Composition du moteur et construction de l'epoch runner
|   |   |-- batch/                Etat par batch, objectifs et execution
|   |   |-- epoch/                Epoch runner, builder et policies train/evaluation
|   |   |-- optim/                Construction de l'optimiseur et du scheduler
|   |   `-- tasks/                Tetes, contraintes, pertes, metriques et regularisation
|   |-- instrumentation/
|   |   |-- builder.py            Construction du dispatcher de callbacks
|   |   |-- callbacks/            Dispatch callbacks, logging et hooks de tracking
|   |   |-- dashboards/           Adaptateurs TensorBoard et MLflow
|   |   `-- formatters/           Rendu et formatage de rapports
|   |-- orchestration/
|   |   |-- builder.py            Construction de l'orchestration de session
|   |   |-- catalog.py            Index structure des checkpoints et politique de sélection finale
|   |   |-- policy/               Policies d'epoch et de phase
|   |   |-- run_record.py         Enveloppe immuable d'identité et de statut terminal de session
|   |   `-- runner/               Runners continuous et curriculum
|   |-- factory.py                Factory de session
|   |-- logger.py                 Logging propre a la session
|   `-- preview.py                Inférence d'aperçu et sélection de bloc représentatif
|
|-- study/
|   |-- analysis/                 Enveloppes SweepSummary et classement/analyse Pareto des essais
|   |-- baseline/                 Exécution, reprise et promotion d'études de référence multi-graines
|   |-- catalog/                  Catalogue en ajout seul (v0.2.0) et comparaison d'entrées
|   `-- sweep/                    Sweeps Optuna ancrés sur référence, préréglages et rejeu FixedTrial
|
|-- testing/
|   |-- pre_harmonize.py          Générateur synthétique de GeoTIFF et manifestes pré-harmonisation
|   |-- pre_mosaic.py             Générateur synthétique multi-tuiles pour démos de mosaïque
|   `-- tiff.py                   Assistants d'écriture GeoTIFF synthétiques de bas niveau
|
|-- visual/
|   |-- color.py                  Palettes canoniques et colorisation catégorielle/continue
|   |-- curves.py                 Tracé des courbes de perte et métriques multi-têtes
|   |-- diagnostics.py            Matrices de confusion et graphiques de performance par classe
|   |-- preview.py                Aperçus qualitatifs de segmentation et rendu des erreurs
|   `-- spatial.py                Grille monde, fréquences de classes et composites spectraux
```

### Notes Sur Les Frontieres Actuelles

- `adapters/` reste volontairement mince: il traduit les entrees API/CLI en
  appels d'execution configures.
- `execution/` possede le dispatch des pipelines nommes; le travail specifique
  est delegue a `geopipe/`, `session/`, `models/`, `artifacts/` et `study/`.
- `configs/hydra/` contient la composition YAML runtime, tandis que
  `configs/schema/` contient les contrats Python structures.
- `geopipe/` possede la preparation geospatiale jusqu'aux `DataSpecs`; le
  chargement des donnees pour l'entrainement commence dans `session/data/`.
- `geopipe/rasters/` constitue l'abstraction centralisée et exclusive pour toutes
  les opérations d'E/S rasters, la lecture de fenêtres, la validation de
  géométrie/SCR et la reprojection, éliminant les appels directs à rasterio.
- `knowledge/` fournit des ressources écologiques de domaine découplées, la
  validation taxonomique et les espaces de plongements, configurés via
  `execution.knowledge_dir`.
- `models/` possede uniquement la construction des reseaux. Les objectifs,
  metriques, optimiseurs et taches vivent dans `session/engine/`.
- `session/` est la couche runtime principale. `factory.py` selectionne un
  session runner; `data/` construit les dataloaders, `engine/` compose
  l'execution par batch et par epoch, et `orchestration/` choisit
  l'entrainement continu ou par curriculum.
- `session/contracts/` fournit les protocoles partages de donnees,
  d'observateur et de phase; les exports paresseux des packages sont reserves
  aux consommateurs publics, et non aux dependances internes entre modules.
- La configuration Hydra de session suit ces frontieres: `dataloader` et le
  groupe `engine` imbrique (execution, optimisation, planification et taches)
  sont distincts des parametres de monitoring, curriculum et reprise de
  `orchestration`.
- `execution/pipelines/` orchestre les étapes géospatiales via les exécuteurs
  publics du module racine `landseg.geopipe` (`stages.py`), tandis que les
  sous-packages internes de `geopipe/` (`harmonize`, `ingest`, `prepare`)
  conservent leurs triades symétriques (`context.py`, `logger.py`, `pipeline.py`)
  régies par `contracts/`.
- Les recettes orientées tâches sous `configs/*.yaml` se résolvent directement
  dans les contrats Hydra structurés sans couche de traduction intermédiaire.
- `execution/preflight/` est un moteur d'inspection déclaratif piloté par catalogue.
  Les suites de préparation par cible sont définies comme données dans `catalog.py`
  et évaluées via des vérifications catégorisées dans `checks/`. Les sondes de contrat
  de domaine délèguent via `geopipe/validation.py` (`landseg.geopipe.validate_*`).
- La validation avant vol est diagnostique : réussir preflight confirme la présence
  des prérequis mais ne garantit pas la réussite de l'exécution. Le filtrage effectif
  est assuré par la validation des schémas de configuration (`configs/schema/`) et
  les constructeurs de contexte d'exécution (`build_*_context`).
- Les consommateurs inter-paquets (`execution/`, `scripts/`, `notebooks/`, `tests/`)
  importent strictement via les façades paresseuses à 2 segments (`landseg.<pkg>`,
  ainsi que `landseg.adapters.{api,cli}`), sous le contrôle de
  `tests/unit/test_00_guards.py`.
- Les façades `__init__.py` des paquets délèguent la résolution paresseuse PEP 562
  (`__getattr__` et `__dir__`) à `landseg._lazy.attach`, `src/landseg/__init__.py`
  restant limité aux métadonnées du paquet et les marqueurs vides sans exports.
- `visual/` est une couche de présentation pure sans état opérant sur les contrats
  `core` (`DataSpecs`, `InferStepResults`), des enregistrements en mémoire et
  des chemins PNG explicites (sans importation de `artifacts/` ni découverte de
  dossiers) ; l'inférence d'aperçu réside dans `session/preview.py`.
