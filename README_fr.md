# Cadre de classification multimodale de l'occupation du sol

[English](README.md) | [Francais](README_fr.md)

> Resume en langage clair:
> Ce projet prepare des donnees raster geospatiales et entraine des modeles
> d'apprentissage profond pour la classification de l'occupation du sol au
> niveau du pixel. Il organise les donnees en artefacts reutilisables, construit
> des modeles de segmentation a partir de la configuration, et execute des
> workflows reproductibles d'entrainement, d'evaluation et d'etude.

`landseg` est un cadre modulaire, oriente artefacts, pour la segmentation de
l'occupation du sol. Il combine l'imagerie satellite, des entrees
topographiques optionnelles et des caracteristiques de domaine optionnelles au
moyen d'un pipeline geospatial deterministe et d'un runtime PyTorch base sur
des sessions.

La pile de modeles actuelle est centree sur des modeles de segmentation
configurables de type U-Net, y compris des corps U-Net, U-Net++ et U-Net+++.
Le runtime prend en charge les sorties multi-tetes, les pertes configurables,
les metriques de segmentation, le cablage des optimiseurs, les callbacks et les
adaptateurs de tableaux de bord. La configuration est separee entre des
parametres racine destines a l'utilisateur et l'arborescence Hydra/schema
structuree fournie avec le package.

## Etat Du Projet

Ce depot est en developpement actif de recherche et d'experimentation. Le
workflow principal de preparation des donnees et d'entrainement des modeles est
utilisable, mais les frontieres de modules, les surfaces de configuration et
les API avancees d'etude peuvent encore evoluer.

Actuellement utilisable:

- Ingestion des donnees et preparation propre a l'experience
- Construction de grilles, domaines, blocs de donnees, manifestes et
  datasets a partir d'artefacts
- Commandes d'entrainement et d'evaluation autonome des modeles
- Inference GeoTIFF tuilee avec chevauchement (`model-predict`, ADR-0074)
- Diagnostics de surapprentissage pour valider la chaine de bout en bout
- Moteur de validation d'aptitude avant vol
- Chemins de code pour les adaptateurs TensorBoard et MLflow
- Points d'entree de commande pour le sweep d'etude et l'analyse d'etude orientes Optuna
- Architecture de notebooks de production, widgets interactifs et sécurité
  d'interruption (`landseg.runtime`, ADR-0066, ADR-0069)
- Sous-système MLOps d'entreprise, intégration Unity Catalog Volumes & Model
  Registry (`landseg.mlops`, ADR-0066)
- Visualisation sans interface : courbes d'entraînement, aperçus de prédiction,
  diagnostics d'évaluation et graphiques spatiaux (`landseg.visual`, ADR-0069)
- Études de référence reproductibles multi-graines, `BaselineCatalog` en ajout
  seul, sweeps Optuna ancrés sur référence, promotion de candidats `FixedTrial`
  et publication filtrée vers Unity Catalog (`landseg.study`, `landseg.mlops`,
  ADR-0071, ADR-0072)

Encore en maturation:

- Ergonomie de l'API programmatique publique
- Garanties de configuration pour les etudes/sweeps
- Exports d'evaluation et schemas de rapports standardises
- Garanties de compatibilite a long terme pour les champs de configuration internes

## Documentation

- [Vue d'ensemble de l'architecture](./docs/ARCHITECTURE.md)
- [Structure du depot](./docs/project_structure_fr.md)
- [Conventions du dépôt](./docs/repo_conventions_fr.md)
- [Schema du workflow](./docs/workflow_chart_fr.md)
- [Guide de preparation des donnees](./docs/data_preparation_fr.md)
- [Guide de preparation avant vol](./docs/preflight_readiness_fr.md)
- [Notebooks interactifs](./notebooks/README_fr.md)
- [Référence de la suite de tests](./tests/README_fr.md)
- [Decisions d'architecture](./docs/ADRs/)

## Concepts Cles

### Artefacts De Fondation

Les rasters bruts sont transformes en artefacts reutilisables alignes sur une
grille, par exemple des grilles monde, cartes de domaine, blocs de donnees,
manifestes et schemas. Ces artefacts font le lien entre les formats raster
geospatiaux et les entrees d'entrainement orientees tenseurs.

### DataSpecs

Les artefacts prepares sont assembles en `DataSpecs`, qui decrivent les entrees
du modele, les partitions du dataset, la normalisation, la structure des
classes et les autres contrats de donnees utilises par le runtime.

### Modeles

Les modeles sont construits depuis la configuration via `landseg.models`. La
couche modele possede la construction des reseaux neuronaux: backbones, frames,
tetes, helpers de domaine, conditionnement et validation de surete. Les
objectifs d'entrainement et les metriques restent dans le runtime de session,
plutot que dans les definitions de modeles.

### Sessions

Les sessions assemblent la surface runtime pour l'entrainement ou l'evaluation:

- datasets et dataloaders
- liaisons des modeles
- tetes, pertes, metriques, contraintes et taches de regularisation
- optimiseurs
- executors d'epoch et de runtime
- callbacks, tracking, tableaux de bord et formatage de rapports
- politiques d'orchestration et runners

### Couche D'Execution

La couche d'execution dispatche une commande nommee (pipelines d'execution
atomiques ou workflows composites), resout la configuration, coordonne la
resolution des artefacts et delegue le travail aux factories et runners de
session. Les implementations restent volontairement minces.

## Installation

Python 3.12 ou plus recent est requis.

```bash
pip install .
```

Cela installe la commande console `landseg`:

```bash
landseg command=default
```

Pour executer dans des environnements distants (tels que des noeuds de calcul
Databricks ou des machines virtuelles) sans installer le package, vous pouvez
utiliser le script de demarrage :

```bash
python scripts/run.py command=default
```

## Configuration

Les flux de travail sont pilotés par des recettes modulaires spécifiques aux
tâches sous `configs/*.yaml` (telles que `world_grid.yaml`, `data_harmonize.yaml`,
`data_ingest.yaml`, `data_prepare.yaml`, `model_train.yaml`, `model_predict.yaml` et `end_to_end/`).
Les recettes se résolvent directement dans l'arborescence de configuration Hydra
structurée. Les utilisateurs peuvent spécifier une recette via `--recipe <chemin>`
(ou `execution.recipe_fpath`).

Les couches de configuration sont :

- Recettes par tâche : `configs/*.yaml` (ou fichiers de recettes externes)
- Défauts de composition Hydra du package : `src/landseg/configs/hydra/`
- Contrats de configuration Python structurés : `src/landseg/configs/schema/`
- I/O d'étapes découplées : chaque étape accepte explicitement `output_dpath` et
  `upstream_dpath`, permettant de cibler indépendamment les volumes cloud et le
  stockage lakehouse ([ADR-0067](./docs/ADRs/ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md))
- Replis de chemins de base : macro de commodité auxiliaire via `execution.exp_root` (`LANDSEG_EXP_ROOT`,
  défaut `None` / `./experiment`), `execution.recipe_dir` (`LANDSEG_RECIPE_DIR`,
  défaut `./configs`) et `execution.knowledge_dir` (`LANDSEG_KNOWLEDGE_DIR`,
  défaut `./knowledge`)
- Surcharges de développement : résolues depuis le chemin défini dans
  `execution.dev_cfg` (généralement via la variable d'environnement
  `AUX_SETTINGS_PATH`)

Avant d'exécuter les pipelines de données, lisez le
[guide de préparation des données](./docs/data_preparation_fr.md) et organisez
les entrées locales sous la racine d'expérience configurée.

## Utilisation Des Commandes

Les noms de commandes sont enregistres dans `landseg.execution.executor`.

### 0. Génération De La Grille Monde

Construit et persiste l'artefact de grille monde canonique pour le tuilage
spatial à partir d'un raster de référence ou de paramètres d'étendue explicites.

```bash
landseg command=world-grid
```

### 1. Harmonisation Des Données

Harmonise, reprojette et rééchantillonne les rasters bruts (features, labels
et masques de domaine) sur le canevas de la grille monde.

```bash
landseg command=data-harmonize
```

### 2. Ingestion Des Donnees

Construit les blocs de données canoniques non partitionnés à partir des
rasters harmonisés et de la grille monde.

```bash
landseg command=data-ingest
```

### 3. Preparation Des Donnees

Construit les artefacts propres a l'experience a partir des blocs de donnees
ingeres, y compris le partitionnement géographique par AOI, les splits, la
normalisation et les schemas.

```bash
landseg command=data-prepare
```

### 4. Entrainement Du Modele

Construit et execute une session complete d'entrainement a partir des artefacts
prepares.

```bash
landseg command=model-train
```

### 5. Evaluation Du Modele

Execute l'evaluation a partir des artefacts prepares et d'un checkpoint entraine.

```bash
landseg command=model-evaluate command.model_evaluate.checkpoint=path/to/checkpoint
```

### 5b. Prediction Geospatiale Tuilee

Execute une inference tuilee avec chevauchement sur un GeoTIFF multi-bandes a
partir d'un checkpoint, d'une entree du catalogue de reference ou d'un URI
MLflow `pyfunc_model_meta/v0.2.0`.

```bash
landseg command=model-predict inference.input_raster=path/to/scene.tif inference.checkpoint=path/to/checkpoint
```

### 6. Diagnostic De Surapprentissage

Execute un diagnostic contraint de bout en bout sur un petit perimetre pour
valider le cablage du modele, du dataset, des pertes, de l'optimiseur, des
metriques et de l'execution.

```bash
landseg command=diagnose-overfit
```

### 7. Sweep D'Etude

Execute le point d'entree de sweep oriente Optuna.

```bash
landseg command=study-sweep
```

### 8. Analyse D'Etude

Analyse les resultats d'etude via le point d'entree d'analyse.

```bash
landseg command=study-analysis
```

### 9. Validation Avant Vol (Pre-Flight)

Execute des audits non destructifs avant vol pour verifier les dependances,
l'integrite des registres, les contrats spatiaux et les ressources de calcul
avant de lancer des traitements lourds.

```bash
# Auditer l'environnement complet ou des cibles specifiques de pipeline
landseg command=preflight # passer en revue toutes les commandes
landseg command=preflight execution.preflight_target=model-train # commandes ciblées
```

Pour les specifications detaillees des sondes, codes de statut et tableaux
de bord, consultez le [guide de preparation avant vol](./docs/preflight_readiness_fr.md).

## Organisation Des Artefacts Et Des Sorties

Dans les flux de travail locaux, l'I/O de l'expérience est normalement placée
sous le répertoire d'expérience configuré :

```text
experiment/
|-- input/        Entrees source locales
|-- artifacts/    Artefacts generes reutilisables
|-- sessions/     Executions de sessions d'entrainement, d'evaluation et de diagnostic
|-- predictions/  Sorties d'inference geospatiale tuilee
`-- preflight/    Rapports de validation preliminaire exportes
```

Dans les environnements cloud et distribués (tels que les volumes Databricks Unity Catalog),
les étapes fonctionnent avec une I/O entièrement découplée ([ADR-0067](./docs/ADRs/ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md)).
Chaque étape accepte des répertoires `output_dpath` et `upstream_dpath` explicites,
permettant aux grilles mondiales, rasters harmonisés, pools de blocs ingérés,
jeux de données préparés et exécutions d'entraînement de résider sur des volumes
de stockage distincts.

Les artefacts sont destines a servir de source de verite pour la
reproductibilite. Le framework resout, reutilise, reconstruit ou valide les
artefacts via un code centralise de politiques d'artefacts, plutot que de
demander aux utilisateurs de gerer manuellement les fichiers intermediaires.

## Frontieres Du Package

L'organisation actuelle du code source est:

```text
src/landseg/
|-- adapters/        Surfaces d'entree CLI et API programmatique
|-- artifacts/       Chemins, persistance, politiques, checkpoints
|-- configs/         Defaults Hydra YAML et schemas de config structures
|-- core/            Contrats partages et types de resultats
|-- execution/       Dispatch de commandes, pipelines, workflows et moteur avant-vol
|-- geopipe/         Sous-système rasters, grille, harmonisation, ingestion, préparation
|-- inference/       Moteur et runner d'inférence tuilée bornée par bandes
|-- knowledge/       Validation de taxonomie, plongements d'espèces, matrices de similarité
|-- mlops/           Registre de modèles Unity Catalog et stockage Optuna
|-- models/          Frames, backbones, tetes, conditionnement, factories
|-- runtime/         Plateforme hôte, matériel, concurrence, logging, widgets, validation
|-- session/         Donnees runtime, moteurs, taches, instrumentation, orchestration
|-- study/           Utilitaires de sweep et d'analyse
|-- testing/         Données synthétiques pour les tests et les exécutions de notebooks
`-- visual/          Graphiques sans interface, palettes, aperçus et diagnostics
```

Chaque package de premier niveau expose une façade publique paresseuse; les
autres sous-systèmes importent uniquement depuis cette façade (ADR-0069). Pour
une carte plus complete, consultez
[docs/project_structure_fr.md](./docs/project_structure_fr.md).

## Suivi Et Instrumentation

Les evenements d'entrainement et d'evaluation sont emis via une instrumentation
basee sur des callbacks. Le code actuel inclut:

- dispatch de callbacks et callbacks de logging
- hooks de tracking pour entrainement, validation et inference
- adaptateur de tableau de bord TensorBoard
- adaptateur de tableau de bord MLflow
- helpers de formatage de rapports, les figures etant rendues par
  `landseg.visual`

Ces surfaces sont encore affineees, surtout pour la generation standardisee
d'apercus, les exports d'evaluation et les rapports de comparaison.

## Feuille De Route

Recemment complete ou stabilise :

- Pipeline d'inférence géospatiale tuilée et de prédiction raster ([ADR-0074](./docs/ADRs/ADR-0074-geospatial-tiled-inference-pipeline.md)) :
  pipeline `model-predict`, `InferenceConfig`, `PredictionPaths`,
  `normalize_image_window`, `iter_tiled_windows`, `TiledGeoTIFFWriter` mis en
  scène en scratch local, `TiledInferenceEngine` et `TiledInferencer` bornés
  par bandes, `pyfunc_model_meta/v0.2.0`, `ModelPredictConfigurator` et
  `notebooks/04_model_predict.ipynb`.

- Refonte du système de tests par contrats de frontière ([ADR-0073](./docs/ADRs/ADR-0073-boundary-contract-test-system-overhaul.md)) :
  suites à deux couches orientées contrats, gardes AST des niveaux de
  dépendances et façades dans `tests/unit/test_00_guards.py`, données
  synthétiques isolées et CI automatisée (`pylint`, `pyright`, `pytest`).
- Sweeps ancrés sur référence et promotion de candidats ([ADR-0072](./docs/ADRs/ADR-0072-baseline-anchored-sweeps-and-candidate-promotion.md)) :
  `SweepPaths`, `BaselineCatalog` v0.2.0, `SweepSummary` (`sweep_summary/v0.1.0`),
  rejeu `FixedTrial` vers `study-baseline` et publication filtrée par
  amélioration dans Unity Catalog.
- Études de référence reproductibles et catalogue de modèles ([ADR-0071](./docs/ADRs/ADR-0071-reproducible-baseline-studies-and-model-catalog.md)) :
  exécution déterministe multi-graines `study-baseline`, isolation du jeu `test`
  et traçabilité dans le catalogue en ajout seul `BaselineCatalog`.
- Poignées de chemins d'artefacts et résolution finale des checkpoints ([ADR-0070](./docs/ADRs/ADR-0070-artifact-path-handles-and-final-checkpoint-resolution.md)) :
  poignées `artifacts.paths` sans effets de bord avec `allocate_run` explicite,
  résolution de session par marqueurs `resolve_session_run`,
  `session.CheckpointCatalog` résolvant `.final` selon la politique
  `last_phase_best`, et `landseg.visual` strictement chemin-en-entrée /
  chemin-en-sortie sans dépendance à `artifacts`.
- Renforcement des frontières des modules de premier niveau ([ADR-0069](./docs/ADRs/ADR-0069-first-class-module-boundary-hardening-and-subsystem-streamlining.md)) :
  retrait de `landseg.utils` et `landseg.notebooks`, façades publiques
  paresseuses pour chaque package de premier niveau, dépendance à sens unique
  `geopipe` -> `knowledge`, et `landseg.visual` dédié au rendu, alimenté par
  l'inférence de `session`.
- I/O raster infonuagique et durcissement de l'exécution ([ADR-0068](./docs/ADRs/ADR-0068-cloud-raster-io-and-execution-hardening.md)) :
  mise en scène sur disque local, reprojection matérialisée en GeoTIFF,
  écriture séquentielle des npz pour les Volumes Unity Catalog, sous-système
  `landseg.runtime` et choix du dtype AMP selon le matériel.
- I/O d'étapes découplées et racine d'expérience auxiliaire ([ADR-0067](./docs/ADRs/ADR-0067-decoupled-stage-io-and-auxiliary-experiment-root.md)) :
  unification canonique de `upstream_dpath` et `output_dpath` sur tous les
  configurateurs d'API, transfert de lignée amont unique via `PreparedSchema` avec
  résolution défensive de bundles frères, découplage des schémas d'`exp_root`,
  `ArtifactPaths` autonomes avec validation `match-case`, et mise à jour des flux
  de travail dans les notebooks.
- Architecture de notebooks de production et intégration Databricks :
  `NotebookWidgets` multi-environnements, télémétrie visuelle en cellule,
  sécurité des processus (`safe_training_session`) et préparation à
  l'orchestration multi-tâches (ADR-0066; désormais dans `landseg.runtime` et
  `landseg.visual`).
- Sous-système MLOps d'entreprise (`landseg.mlops`) : intégration Unity Catalog
  Volumes et Model Registry, détection d'environnement d'exécution, traçabilité
  de lignée et synchronisation de stockage Optuna à deux niveaux (ADR-0066).
- API fluide ergonomique de compilation de manifestes : `DatasetManifestBuilder`
  avec validation rapide des contrats et export YAML/JSON unifié (ADR-0065).
- Gestionnaires d'étapes geopipe et intégration des audits d'aptitude avant vol
  (ADR-0064).
- Sous-système centralisé d'opérations rasters (`landseg.geopipe.rasters`) et
  mosaïques virtuelles GDAL VRT sans duplication de pixels (ADR-0062).

Objectifs a court et moyen terme :

- Stabilisation des formats de rapports de metriques et outils de comparaison
  inter-runs.
- Rapports étendus d'évaluation des modèles et visualisations des prédictions
  pour exécutions autonomes.

Objectifs a plus long terme :

- Runners de workflow a etat avec orchestration DAG, reprise sur incident et
  rejeu d'etapes (ADR-0060 Section 6.3).
- Architecture d'apprentissage continu et memoire tampon de rejeu (ADR-0052).
- Ajout de nouvelles familles de modeles au-dela de la pile U-Net actuelle
  (ex. transformeurs visuels).
- Chemins d'export stables pour la production (ONNX, TorchScript).
- Prise en charge de flux d'analyse inter-experiences plus riches.

## Contribution

Ce projet reste experimental. Les contributions devraient preserver la
separation actuelle entre preparation geospatiale, cycle de vie des artefacts,
construction des modeles, runtime de session et pipelines d'execution.

Avant les grands changements structurels, consultez les ADR dans
[docs/ADRs/](./docs/ADRs/) et ajoutez ou mettez a jour un ADR lorsqu'une
decision change la responsabilite des modules, les contrats runtime ou le
comportement visible par l'utilisateur.

## Licence

Distribue sous la licence Apache, Version 2.0. Consultez [LICENSE](./LICENSE)
et [NOTICE](./NOTICE) pour plus de details.

Copyright Sa Majeste le Roi du chef de l'Ontario, represente par le ministre
des Richesses naturelles, 2026.

Copyright Imprimeur du Roi pour l'Ontario, 2026.
