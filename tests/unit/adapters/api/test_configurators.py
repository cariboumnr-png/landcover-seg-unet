# =========================================================================== #
#            Copyright © His Majesty the King in right of Ontario,            #
#         as represented by the Minister of Natural Resources, 2026.          #
#                                                                             #
#                      © King's Printer for Ontario, 2026.                    #
#                                                                             #
#       Licensed under the Apache License, Version 2.0 (the 'License');       #
#          you may not use this file except in compliance with the            #
#                                  License.                                   #
#                  You may obtain a copy of the License at:                   #
#                                                                             #
#                  http://www.apache.org/licenses/LICENSE-2.0                 #
#                                                                             #
#    Unless required by applicable law or agreed to in writing, software      #
#     distributed under the License is distributed on an 'AS IS' BASIS,       #
#      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        #
#                                   implied.                                  #
#       See the License for the specific language governing permissions       #
#                       and limitations under the License.                    #
# =========================================================================== #

'''Unit tests for API configurator classes.'''

# standard imports
import subprocess
import sys
# third-party imports
import pytest
# local imports
import landseg.adapters.api.configurators as configurators
import landseg.artifacts as artifacts
import landseg.configs.schema.base as cfg_base


# ----- `WorldGridConfigurator` tests
def test_world_grid_configurator(tmp_path):
    '''
    Given: Parameters for world grid canonical lifecycle.
    When: Chaining methods on `WorldGridConfigurator`.
    Then: Correctly populate underlying `RootConfig` and validate.
    '''
    ref_tif = tmp_path / 'ref.tif'
    ref_tif.write_text('ref')

    cfg_builder = configurators.WorldGridConfigurator(
        experiment_root=str(tmp_path),
    )
    cfg_builder.set_grid(
        tile_size=256,
        tile_stride=128,
        crs='EPSG:3161',
        reference_raster=str(ref_tif)
    ).set_output(
        output_dpath=str(tmp_path / 'world_grids')
    )

    root = cfg_builder.running_root_config
    assert root.command == 'world-grid'
    assert root.data.world_grid.manual_specs.crs_string == 'EPSG:3161'
    assert root.data.world_grid.ref_fpath == str(ref_tif)
    assert root.data.world_grid.tile_size == (256, 256)
    assert root.data.world_grid.tile_stride == (128, 128)
    assert root.data.world_grid.output_dpath == str(tmp_path / 'world_grids')


# ----- `DataHarmonizationConfigurator` tests
def test_data_harmonization_configurator(tmp_path):
    '''
    Given: Parameters for data harmonization ETL.
    When: Chaining methods on `DataHarmonizationConfigurator`.
    Then: Correctly populate underlying `RootConfig` and validate.
    '''
    manifest_json = tmp_path / 'manifest.json'
    manifest_json.write_text('[]')

    cfg_builder = configurators.DataHarmonizationConfigurator(
        experiment_root=str(tmp_path),
    )
    cfg_builder.set_grid(
        tile_size=512,
        tile_stride=64,
    ).set_dataset_manifest(
        dataset_manifest=str(manifest_json),
    ).set_resampling(
        continuous='bilinear',
        categorical='nearest'
    ).set_output(
        output_dpath=str(tmp_path / 'harmonized')
    ).set_upstream(
        upstream_dpath=str(tmp_path / 'world_grids')
    )

    root = cfg_builder.running_root_config
    assert root.command == 'data-harmonize'
    assert root.data.world_grid.tile_size == (512, 512)
    assert root.data.world_grid.tile_stride == (64, 64)
    assert root.data.world_grid.output_dpath == str(tmp_path / 'world_grids')
    assert root.data.harmonization.dataset_manifest == str(manifest_json)
    assert root.data.harmonization.resampling_continuous == 'bilinear'
    assert root.data.harmonization.resampling_categorical == 'nearest'
    assert root.data.harmonization.output_dpath == str(tmp_path / 'harmonized')


# ----- `DataIngestionConfigurator` tests
def test_data_ingestion_configurator(tmp_path):
    '''
    Given: Parameters for data ingestion pipeline.
    When: Chaining methods on `DataIngestionConfigurator`.
    Then: Correctly populate rebuild, harmonization run, and
        feature engineering.
    '''
    cfg_builder = configurators.DataIngestionConfigurator(
        experiment_root=str(tmp_path),
    )
    cfg_builder.set_rebuild(
        rebuild=True
    ).set_harmonization_run(
        target=1
    ).set_feature_engineering(
        add_topo=['slope', 'tpi'],
        add_spectral=['ndvi', 'ndmi'],
    ).set_collision_policy('overwrite')

    root = cfg_builder.running_root_config
    assert root.command == 'data-ingest'
    assert root.data.ingestion.rebuild is True
    assert root.data.ingestion.harmonization_run == 1
    assert root.data.ingestion.datablocks.add_topo == ['slope', 'tpi']
    assert root.data.ingestion.datablocks.add_spectral == ['ndvi', 'ndmi']
    assert root.data.ingestion.datablocks.collision_policy == 'overwrite'



# ----- `DataPreparationConfigurator` tests
def test_data_preparation_configurator(tmp_path):
    '''
    Given: Parameters for data preparation pipeline.
    When: Chaining methods on `DataPreparationConfigurator`.
    Then: Correctly populate partition and scheme settings.
    '''
    cfg_builder = configurators.DataPreparationConfigurator(
        experiment_root=str(tmp_path),
    )
    cfg_builder.set_features(
        features={'sentinel2': 'rgb_nir'}
    ).set_targets(
        targets={'landcover': 'binary'}
    ).set_partition(
        validation_blocks_ratio=0.15,
        test_holdout_blocks_ratio=0.05
    ).set_oversampling(
        target_head='class_head',
        reward_classes={1: 2.0}
    ).set_rebuild(
        rebuild=True
    )

    root = cfg_builder.running_root_config
    assert root.command == 'data-prepare'
    assert root.data.preparation.datasetview.features == {'sentinel2': 'rgb_nir'}
    assert root.data.preparation.datasetview.targets == {'landcover': 'binary'}
    assert root.data.preparation.partition.val_ratio == 0.15
    assert root.data.preparation.partition.test_ratio == 0.05
    assert root.data.preparation.datasetview.focal_target == 'class_head'
    assert root.data.preparation.scoring.reward == {1: 2.0}
    assert root.data.preparation.rebuild is True


# ----- `TrainingSessionConfigurator` tests
def test_training_session_configurator(tmp_path):
    '''
    Given: Parameters for model training session.
    When: Chaining methods on `TrainingSessionConfigurator`.
    Then: Correctly populate model, optimizer, data loader, and tasks.
    '''
    cfg_builder = configurators.TrainingSessionConfigurator(
        experiment_root=str(tmp_path),
    )

    cfg_builder.set_model(
        body='unet',
        bottleneck='conv',
        base_channel=64
    ).set_optimization(
        optimizer='AdamW',
        learning_rate=1e-3,
        weight_decay=1e-4,
        scheduler='CosAnneal'
    ).set_data_loading(
        batch_size=16,
        patch_size=256
    ).set_domain_source(
        category_domain='sample_domain_1',
        continuous_domain=None
    ).set_tasks(
        logit_adjust_alpha=0.5,
        exclude_classes={'class_head': [255]},
        loss_weights={'ce': 1.0},
        head_weights={'class_head': 1.0}
    ).set_runtime(
        max_epochs=10,
        active_heads=['class_head'],
        patience_epoch=5,
        track_heads={'class_head': 1.0}
    ).set_seed(123, deterministic=True)

    root = cfg_builder.running_root_config
    assert root.command == 'model-train'
    assert root.models.model_body == 'unet'
    assert root.models.bottleneck == 'conv'
    assert root.models.model_body_registry['unet'].base_ch == 64
    assert root.session.engine_optim.opt_cls == 'AdamW'
    assert root.session.engine_optim.lr == 1e-3
    assert root.session.dataloader.batch_size == 16
    assert root.session.dataloader.patch_size == 256
    assert root.session.seed == 123
    assert root.session.deterministic is True
    assert root.data.specification.domain_ids_name == 'sample_domain_1'


# ----- `BaseConfigurator.preflight` tests
def test_configurator_preflight(mocker, tmp_path):
    '''
    Given: A configurator instance.
    When: Calling `.preflight()` on the configurator.
    Then: Delegate to `api.run_preflight` with current configuration.
    '''
    mock_run_preflight = mocker.patch(
        'landseg.adapters.api.api.run_preflight',
        return_value='report'
    )
    cfg_builder = configurators.WorldGridConfigurator(
        experiment_root=str(tmp_path),
    )
    res = cfg_builder.preflight(strict=True)

    assert res == 'report'
    mock_run_preflight.assert_called_once()
    assert mock_run_preflight.call_args.args[1] == 'world-grid'
    assert mock_run_preflight.call_args.kwargs['strict'] is True


# ----- Canonical Decoupled & E2E Resolution Tests
def test_canonical_decoupled_configurators(tmp_path):
    '''
    Given: Explicit output and upstream paths without `experiment_root`.
    When: Instantiating configurators in standalone recipe mode.
    Then: Wire output and upstream paths on the underlying `RootConfig`.
    '''
    grid_out = tmp_path / 'grids'
    harm_out = tmp_path / 'harmonized'
    ingest_out = tmp_path / 'ingested'
    prep_out = tmp_path / 'prepared'
    results_out = tmp_path / 'results'

    # 1. WorldGridConfigurator
    wg = configurators.WorldGridConfigurator(output_dpath=grid_out)
    assert wg.running_root_config.data.world_grid.output_dpath == str(grid_out)

    # 2. DataHarmonizationConfigurator
    dh = configurators.DataHarmonizationConfigurator(
        output_dpath=harm_out,
        upstream_dpath=grid_out,
    )
    assert dh.running_root_config.data.harmonization.output_dpath == str(harm_out)
    assert dh.running_root_config.data.world_grid.output_dpath == str(grid_out)

    # 3. DataIngestionConfigurator
    di = configurators.DataIngestionConfigurator(
        output_dpath=ingest_out,
        upstream_dpath=harm_out,
    )
    assert di.running_root_config.data.ingestion.output_dpath == str(ingest_out)
    assert di.running_root_config.data.harmonization.output_dpath == str(harm_out)

    # 4. DataPreparationConfigurator
    dp = configurators.DataPreparationConfigurator(
        output_dpath=prep_out,
        upstream_dpath=ingest_out,
    )
    assert dp.running_root_config.data.preparation.output_dpath == str(prep_out)
    assert dp.running_root_config.data.ingestion.output_dpath == str(ingest_out)

    # 5. TrainingSessionConfigurator
    ts = configurators.TrainingSessionConfigurator(
        output_dpath=results_out,
        upstream_dpath=prep_out,
    )
    ts.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_seed(42)
    assert ts.running_root_config.session.output_dpath == str(results_out)
    assert ts.running_root_config.data.preparation.output_dpath == str(prep_out)


def test_training_session_configurator_seed_validation(tmp_path):
    '''
    Given: `TrainingSessionConfigurator` and `BaseConfigurator`.
    When: Validating without seed vs passing `seed`/`deterministic`,
        and validating `'model-evaluate'`.
    Then: Enforce `session.seed` for training and exempt evaluation.
    '''
    unseeded = configurators.TrainingSessionConfigurator(
        experiment_root=tmp_path
    ).set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    with pytest.raises(cfg_base.ConfigValidationError, match='session.seed'):
        _ = unseeded.running_root_config

    seeded = configurators.TrainingSessionConfigurator(
        experiment_root=tmp_path,
        seed=99,
        deterministic=True,
    ).set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    root = seeded.running_root_config
    assert root.session.seed == 99
    assert root.session.deterministic is True

    eval_cfg = configurators.BaseConfigurator(
        'model-evaluate',
        experiment_root=tmp_path,
    )
    assert eval_cfg.running_root_config.session.seed is None


def test_study_sweep_configurator_canonical(tmp_path):
    '''
    Given: Canonical parameters for study sweep without
        `experiment_root`.
    When: Initializing `StudySweepConfigurator` with `output_dpath` and
        `optuna_storage`.
    Then: Set sweep storage, session output, and upstream preparation
        paths.
    '''
    results_out = tmp_path / 'sweep_results'
    prep_out = tmp_path / 'prepared_data'
    prep_out.mkdir(parents=True, exist_ok=True)
    storage = 'sqlite:///' + str(tmp_path / 'custom_optuna.db').replace('\\', '/')

    sweep_cfg = configurators.StudySweepConfigurator(
        output_dpath=results_out,
        upstream_dpath=prep_out,
        optuna_storage=storage,
    )
    sweep_cfg.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    root = sweep_cfg.running_root_config
    assert root.command == 'study-sweep'
    assert root.session.output_dpath == str(results_out)
    assert root.session.seed == 42
    assert root.data.preparation.output_dpath == str(prep_out)
    assert root.study.sweep.seed == 42
    assert root.study.sweep.storage == storage


def test_study_sweep_configurator_set_sweep_and_validation(tmp_path):
    '''
    Given: A `StudySweepConfigurator` instance.
    When: Calling `set_sweep` with valid or unknown presets, or mutating
        `preset_name` before reading `running_root_config`.
    Then: Accept valid presets, raise `ValueError` eagerly in
        `set_sweep`, and validate config in `running_root_config`.
    '''
    prep_out = tmp_path / 'prepared_data'
    prep_out.mkdir(parents=True, exist_ok=True)
    sweep_cfg = configurators.StudySweepConfigurator(
        output_dpath=tmp_path / 'sweep_results',
        upstream_dpath=prep_out,
    )
    sweep_cfg.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    sweep_cfg.set_sweep('my_study', 'quick', 25, direction='minimize')

    root = sweep_cfg.running_root_config
    assert root.study.sweep.study_name == 'my_study'
    assert root.study.sweep.preset_name == 'quick'
    assert root.study.sweep.n_trials == 25
    assert root.study.sweep.direction == 'minimize'

    with pytest.raises(ValueError, match='Unknown preset'):
        sweep_cfg.set_sweep('my_study', 'unknown_preset', 10)

    sweep_cfg.cfg.study.sweep.preset_name = 'unknown_preset'
    with pytest.raises(cfg_base.ConfigValidationError):
        _ = sweep_cfg.running_root_config


def test_study_sweep_configurator_does_not_import_optuna():
    '''
    Given: A fresh Python interpreter importing `landseg.adapters.api`.
    When: Accessing and instantiating `StudySweepConfigurator`.
    Then: Neither `optuna` nor `landseg.study` is imported.
    '''
    probe = (
        'import sys; '
        'import landseg.adapters.api as api; '
        'cfg = api.StudySweepConfigurator(); '
        'cfg.set_sweep("s", "base", 1); '
        'assert "optuna" not in sys.modules; '
        'assert "landseg.study" not in sys.modules'
    )
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_configurator_set_output_and_upstream_dpaths(tmp_path):
    '''
    Given: An initialized configurator.
    When: Calling `set_output` and `set_upstream` fluent methods.
    Then: Update target and upstream paths on the underlying config.
    '''
    ts = configurators.TrainingSessionConfigurator(experiment_root=tmp_path)
    new_results = tmp_path / 'custom_results'
    new_prep = tmp_path / 'custom_prep'

    ts.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_seed(42)
    ts.set_output(new_results).set_upstream(new_prep)
    root = ts.running_root_config

    assert root.session.output_dpath == str(new_results)
    assert root.data.preparation.output_dpath == str(new_prep)


def test_e2e_unified_experiment_root_resolution(tmp_path):
    '''
    Given: An `experiment_root` path.
    When: Initializing configurators with `experiment_root` in e2e mode.
    Then: Cascade default artifact paths under `artifacts/` and
        `results/`.
    '''
    root = tmp_path / 'unified_exp'

    wg = configurators.WorldGridConfigurator(experiment_root=root)
    assert wg.running_root_config.data.world_grid.output_dpath == str(
        root / 'artifacts' / 'world_grids'
    )

    dh = configurators.DataHarmonizationConfigurator(experiment_root=root)
    assert dh.running_root_config.data.harmonization.output_dpath == str(
        root / 'artifacts' / 'harmonized_data'
    )
    assert dh.running_root_config.data.world_grid.output_dpath == str(
        root / 'artifacts' / 'world_grids'
    )

    ts = configurators.TrainingSessionConfigurator(experiment_root=root)
    ts.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_seed(42)
    assert ts.running_root_config.session.output_dpath == str(root / 'results')
    assert ts.running_root_config.data.preparation.output_dpath == str(
        root / 'artifacts' / 'prepared_data'
    )


def test_configurator_from_experiment_root_factories(tmp_path):
    '''
    Given: An experiment root workspace directory.
    When: Instantiating configurators via `from_experiment_root`.
    Then: Correctly populate all canonical subdirectories.
    '''
    root = tmp_path / 'my_exp'

    wg = configurators.WorldGridConfigurator.from_experiment_root(root)
    assert wg.running_root_config.data.world_grid.output_dpath == str(
        root / 'artifacts' / 'world_grids'
    )

    ts = configurators.TrainingSessionConfigurator.from_experiment_root(root)
    ts.set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_seed(42)
    assert ts.running_root_config.session.output_dpath == str(root / 'results')
    assert ts.running_root_config.data.preparation.output_dpath == str(
        root / 'artifacts' / 'prepared_data'
    )


def test_study_baseline_configurator_experiment_root(tmp_path):
    '''
    Given: An experiment root workspace directory.
    When: Configuring `StudyBaselineConfigurator` with baseline, model,
        and optimization settings.
    Then: Populate canonical catalog and session paths and validate.
    '''
    root = tmp_path / 'exp_baseline'
    base = configurators.StudyBaselineConfigurator(
        experiment_root=root,
        deterministic=True,
    )
    base.set_baseline(
        'unet_baseline',
        seeds=[42, 43, 44],
        selection_metric='iou',
        evaluation_metrics=['iou', 'gem'],
        representative_policy='median_seed',
        comparison_class='data_baseline',
        allow_dirty=True,
    ).set_model(
        body='unet',
        bottleneck='conv',
        base_channel=8,
    ).set_optimization(
        optimizer='AdamW',
        learning_rate=1e-3,
        weight_decay=1e-4,
        scheduler='CosAnneal',
    ).set_runtime(
        max_epochs=2,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_device('cpu')

    cfg = base.running_root_config
    assert cfg.command == 'study-baseline'
    assert cfg.session.deterministic is True
    assert cfg.session.output_dpath == str(root / 'results')
    assert cfg.study.baseline.catalog_dpath == str(
        root / 'artifacts' / 'catalog'
    )
    assert cfg.study.baseline.seeds == [42, 43, 44]
    assert cfg.study.baseline.allow_dirty is True


def test_study_baseline_configurator_curriculum_mode(tmp_path):
    '''
    Given: A `StudyBaselineConfigurator` instance.
    When: Enabling curriculum mode via `set_session_mode('curriculum')`.
    Then: Disable early stopping and pass curriculum validation.
    '''
    cfg_builder = configurators.StudyBaselineConfigurator(
        experiment_root=tmp_path / 'exp_curric',
    )
    cfg_builder.set_session_mode('curriculum')
    curric = cfg_builder.cfg.session.orchestration.curriculum
    curric.baseline.phases[0].num_epochs = 2
    cfg = cfg_builder.running_root_config
    assert cfg.session.mode == 'curriculum'
    assert cfg.session.orchestration.curriculum.schema == 'baseline'
    assert cfg.session.orchestration.monitor.allow_early_stop is False


def test_study_baseline_configurator_does_not_import_optuna_or_study():
    '''
    Given: A fresh Python interpreter importing `landseg.adapters.api`.
    When: Accessing and instantiating `StudyBaselineConfigurator`.
    Then: Neither `optuna` nor `landseg.study` is imported.
    '''
    probe = (
        'import sys; '
        'import landseg.adapters.api as api; '
        'cfg = api.StudyBaselineConfigurator(); '
        'cfg.set_baseline("b", seeds=[1, 2, 3]); '
        'assert "optuna" not in sys.modules; '
        'assert "landseg.study" not in sys.modules'
    )
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_study_sweep_and_baseline_linkage_configurators(tmp_path):
    '''
    Given: A persisted catalog entry and `StudySweepConfigurator` /
        `StudyBaselineConfigurator`.
    When: Hydrating via `from_baseline_entry` (with fluent overrides)
        and configuring promotion via `set_sweep_source`.
    Then: Hydrate baseline sections without clobbering subsequent
        `.set_*()` calls and validate promotion linkage (AC-2, AC-10).
    '''
    exp_root = tmp_path / 'exp_link'
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    art.catalog.init_folders()
    art.data_preparation.root.mkdir(parents=True, exist_ok=True)
    art.session.root.mkdir(parents=True, exist_ok=True)

    src_cfg = configurators.StudyBaselineConfigurator(
        experiment_root=exp_root,
    ).set_model(
        body='unetpp',
        bottleneck='conv',
        base_channel=32,
    ).set_data_loading(
        batch_size=16,
        patch_size=128,
    ).set_runtime(
        max_epochs=10,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).running_root_config

    artifacts.Controller[dict](
        art.catalog.entry_fpath('entry_a1'),
        schema_id='baseline_catalog_entry/v0.2.0',
    ).persist({
        'schema_id': 'baseline_catalog_entry/v0.2.0',
        'entry_id': 'entry_a1',
        'selection_metric': 'gem',
        'representative_run': {'seed': 44},
        'resolved_config': src_cfg.as_dict,
    })

    sweep_builder = configurators.StudySweepConfigurator.from_baseline_entry(
        'entry_a1',
        experiment_root=exp_root,
        seed=7,
    ).set_data_loading(
        batch_size=32,
        patch_size=128,
    ).set_runtime(
        max_epochs=3,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    sweep_root = sweep_builder.running_root_config
    assert sweep_root.study.sweep.baseline_entry_id == 'entry_a1'
    assert sweep_root.study.sweep.inherit_baseline is False
    assert sweep_root.study.sweep.seed == 7
    assert sweep_root.study.sweep.selection_metric == 'gem'
    assert sweep_root.models.model_body == 'unetpp'
    assert sweep_root.models.unet_backbone_config.body.base_ch == 32
    assert sweep_root.session.seed == 44
    # Subsequent fluent override is preserved (not clobbered!)
    assert sweep_root.session.dataloader.batch_size == 32
    assert sweep_root.session.orchestration.single_phase.num_epochs == 3

    promo_builder = configurators.StudyBaselineConfigurator(
        experiment_root=exp_root,
    ).set_baseline(
        'unetpp_promoted',
        comparison_class='tuning_experiment',
    ).set_sweep_source(
        'quick_s1',
        trial_number=2,
        use_trial_schedule=True,
    ).set_runtime(
        max_epochs=12,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    promo_root = promo_builder.running_root_config
    assert promo_root.study.baseline.comparison_class == 'tuning_experiment'
    assert promo_root.study.baseline.source_sweep_study == 'quick_s1'
    assert promo_root.study.baseline.source_trial_number == 2
    assert promo_root.study.baseline.use_trial_schedule is True
