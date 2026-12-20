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

'''Boundary contract tests for `landseg.configs` (ARCHITECTURE.md §4.2).'''

# third-party imports
import pytest
import yaml
# local imports
import landseg._constants as c
import landseg.configs as configs


# ----- `RootConfig` composition and serialization contracts
def test_root_config_defaults_and_dict_yaml_round_trip():
    '''
    Given: A customized `RootConfig` serialized to dict and YAML text.
    When: Reconstructing via `RootConfig.from_dict`.
    Then: Preserve nested registries, phase lists, and search tuples.
    '''
    src = configs.RootConfig(command='study-sweep')
    assert isinstance(src.execution, configs.ExecutionContext)
    assert isinstance(src.data, configs.DataConfig)
    assert isinstance(src.models, configs.ModelsConfig)
    assert isinstance(src.session, configs.SessionConfig)
    assert isinstance(src.study, configs.StudyConfig)

    src.models.model_body = 'unetpp'
    src.models.set_base_channel(32)
    src.models.bottleneck = 'transformer'
    src.models.bottleneck_registry['transformer'].num_transformer_blocks = 3
    src.session.seed = 99
    src.session.dataloader.batch_size = 24
    src.session.engine_optim.lr = 3e-4
    src.session.engine_optim.sched_args = {'T_max': 12}
    src.session.orchestration.single_phase.num_epochs = 7
    src.study.optimization.base.learning_rate = (1e-4, 1e-2)
    src.study.sweep.baseline_entry_id = 'entry_001'

    yaml_text = yaml.safe_dump(src.as_dict, sort_keys=False)
    raw = yaml.safe_load(yaml_text)
    rebuilt = configs.RootConfig.from_dict(raw)

    assert rebuilt.models.model_body == 'unetpp'
    assert rebuilt.models.unet_backbone_config.body.base_ch == 32
    assert (
        rebuilt.models.unet_backbone_config.bottleneck.num_transformer_blocks
        == 3
    )
    assert rebuilt.session.seed == 99
    assert rebuilt.session.dataloader.batch_size == 24
    assert rebuilt.session.engine_optim.lr == 3e-4
    assert rebuilt.session.engine_optim.sched_args == {'T_max': 12}
    assert rebuilt.session.orchestration.single_phase.num_epochs == 7
    assert rebuilt.study.optimization.base.learning_rate == (1e-4, 1e-2)
    assert rebuilt.study.sweep.baseline_entry_id == 'entry_001'
    rebuilt.validate()

    with pytest.raises(configs.ConfigValidationError, match='Mapping'):
        configs.RootConfig().update_from_dict(['not-a-dict'])  # type: ignore


def test_root_config_command_and_seed_validation(tmp_path):
    '''
    Given: `RootConfig` configured for invalid, train, eval, or baseline.
    When: Calling `validate()`.
    Then: Enforce command names and command-specific seed rules.
    '''
    with pytest.raises(configs.ConfigValidationError):
        configs.RootConfig(command='unsupported_command').validate()

    cfg_json = tmp_path / 'cfg.json'
    cfg_json.write_text('data', encoding='utf-8')
    ref_tif = tmp_path / 'ref.tif'
    ref_tif.write_text('data', encoding='utf-8')

    valid = configs.RootConfig()
    valid.data.world_grid.mode = 'ref'
    valid.data.world_grid.ref_fpath = str(ref_tif)
    valid.data.world_grid.manual_specs.crs_string = 'EPSG:32617'
    valid.data.harmonization.dataset_manifest = str(cfg_json)
    valid.session.seed = 42
    valid.session.orchestration.single_phase.num_epochs = 10
    valid.validate()

    train_root = configs.RootConfig(command='model-train')
    train_root.session.orchestration.single_phase.num_epochs = 1
    with pytest.raises(configs.ConfigValidationError, match='session.seed'):
        train_root.validate()
    train_root.session.seed = 42
    train_root.validate()

    configs.RootConfig(command='model-evaluate').validate()
    configs.RootConfig(command='model-predict').validate()

    baseline_root = configs.RootConfig(command='study-baseline')
    baseline_root.session.orchestration.single_phase.num_epochs = 2
    baseline_root.validate()
    baseline_root.study.baseline.seeds = []
    with pytest.raises(configs.ConfigValidationError):
        baseline_root.validate()


def test_prediction_config_defaults_validation_and_round_trip():
    '''
    Given: `InferenceConfig` under `RootConfig` with valid and bad values.
    When: Validating and round-tripping through YAML dict conversion.
    Then: Default to 1-based offset, reject invalid options, round-trip.
    '''
    root = configs.RootConfig(command='model-predict')
    pred = root.inference
    assert pred.device == 'auto'
    assert pred.class_index_offset == 1
    assert pred.nodata_value == 255
    assert pred.patch_size == 256
    assert pred.overlap == 64
    assert pred.blend_mode == 'hann'
    assert pred.compress == 'deflate'

    pred.input_raster = '/data/aoi.tif'
    pred.band_order = ['blue', 'green', 'red']
    pred.heads = ['species']
    pred.export_confidence = True
    raw = yaml.safe_load(yaml.safe_dump(root.as_dict, sort_keys=False))
    rebuilt = configs.RootConfig.from_dict(raw)
    assert rebuilt.inference.band_order == ['blue', 'green', 'red']
    assert rebuilt.inference.heads == ['species']
    assert rebuilt.inference.export_confidence is True
    rebuilt.validate()

    bad_cases = (
        ('device', ''),
        ('model_source', 'unknown'),
        ('blend_mode', 'linear'),
        ('compress', 'gzip'),
        ('patch_size', 8),
        ('overlap', 256),
        ('batch_size', 0),
        ('nodata_value', 300),
        ('class_index_offset', 2),
        ('band_order', []),
        ('heads', ['']),
    )
    for attr, bad_val in bad_cases:
        candidate = configs.RootConfig(command='model-predict')
        setattr(candidate.inference, attr, bad_val)
        with pytest.raises(configs.ConfigValidationError):
            candidate.validate()

    # resolved_model_source precedence: mlflow > baseline > checkpoint
    src_cfg = configs.RootConfig(command='model-predict').inference
    assert src_cfg.resolved_model_source is None
    src_cfg.checkpoint = 'm.pt'
    assert src_cfg.resolved_model_source == 'checkpoint'
    src_cfg.baseline_entry_id = 'base_v1'
    assert src_cfg.resolved_model_source == 'baseline'
    src_cfg.mlflow_model_uri = 'models:/demo/1'
    assert src_cfg.resolved_model_source == 'mlflow'
    src_cfg.model_source = 'checkpoint'
    assert src_cfg.resolved_model_source == 'checkpoint'


# ----- `DataConfig` validation contracts
def test_data_grid_harmonize_ingest_and_prepare_validation(tmp_path):
    '''
    Given: `DataConfig` sections for grid, harmonize, ingest, and prepare.
    When: Validating valid defaults and invalid parameter overrides.
    Then: Accept valid configs and fail fast on invalid settings.
    '''
    cfg = configs.DataConfig()
    cfg.specification.domain_ids_name = 'eco_region'
    cfg.specification.domain_vec_name = 'climate_vec'
    assert cfg.specification.domain_ids_name == 'eco_region'

    cfg.world_grid.mode = 'manual'
    cfg.world_grid.manual_specs.crs_string = 'EPSG:32617'
    cfg.world_grid.manual_specs.origin = (0.0, 0.0)
    cfg.world_grid.manual_specs.pixel_size = (10.0, 10.0)
    cfg.world_grid.manual_specs.extent_in_crs_units = (100.0, 100.0)
    cfg.world_grid.validate()

    manifest = tmp_path / 'manifest.json'
    manifest.write_text('dummy', encoding='utf-8')
    cfg.harmonization.dataset_manifest = str(manifest)
    cfg.harmonization.resampling_continuous = 'bilinear'
    cfg.harmonization.resampling_categorical = 'nearest'
    cfg.harmonization.validate()

    for run_val in (None, 1, 'run_0001', '/abs/path/run_0001'):
        cfg.ingestion.harmonization_run = run_val
        cfg.ingestion.validate()
    cfg.ingestion.datablocks.add_topo = ['slope', 'tpi']
    cfg.ingestion.datablocks.add_spectral = ['ndvi', 'nbr']
    cfg.ingestion.validate()

    cfg.preparation.datasetview.features = {
        'sentinel2': 'rgb_nir',
        'spectral': ['ndvi'],
    }
    cfg.preparation.datasetview.valid_pxs = {'image': 0.8, 'label': 0.95}
    cfg.preparation.partition.val_ratio = 0.2
    cfg.preparation.partition.test_ratio = 0.1
    cfg.preparation.scoring.alpha = 0.5
    cfg.preparation.hydration.max_skew_rate = 5.0
    cfg.preparation.validate()


@pytest.mark.parametrize(
    ('mutator', 'exc_type', 'pattern'),
    [
        (
            lambda d: setattr(d.world_grid, 'tile_size', (256, 512)),
            ValueError,
            'Only square blocks',
        ),
        (
            lambda d: setattr(d.world_grid, 'tile_stride', (10, 20)),
            ValueError,
            'equal row/column stride',
        ),
        (
            lambda d: setattr(d.world_grid, 'tile_size', (0, 0)),
            configs.ConfigValidationError,
            '< minimum 1',
        ),
        (
            lambda d: setattr(d.world_grid, 'mode', 'unsupported'),
            configs.ConfigValidationError,
            None,
        ),
        (
            lambda d: (
                setattr(d.world_grid, 'mode', 'manual'),
                setattr(d.world_grid.manual_specs, 'pixel_size', (10.0, 20.0)),
            ),
            ValueError,
            'Only square pixels',
        ),
        (
            lambda d: setattr(d.ingestion, 'harmonization_run', -1),
            configs.ConfigValidationError,
            None,
        ),
        (
            lambda d: setattr(d.ingestion.datablocks, 'add_topo', ['unknown']),
            configs.ConfigValidationError,
            'not in allowed range',
        ),
        (
            lambda d: setattr(
                d.ingestion.datablocks,
                'add_spectral',
                ['unknown'],
            ),
            configs.ConfigValidationError,
            'not in allowed range',
        ),
        (
            lambda d: setattr(
                d.preparation.datasetview,
                'features',
                {'topo': 123},
            ),
            configs.ConfigValidationError,
            'Expected type',
        ),
        (
            lambda d: setattr(
                d.preparation.datasetview,
                'valid_pxs',
                {'image': 1.5},
            ),
            configs.ConfigValidationError,
            '> maximum 1',
        ),
        (
            lambda d: setattr(d.preparation.partition, 'val_ratio', -0.1),
            configs.ConfigValidationError,
            None,
        ),
        (
            lambda d: setattr(d.preparation.scoring, 'alpha', -1.0),
            configs.ConfigValidationError,
            None,
        ),
        (
            lambda d: setattr(d.preparation.hydration, 'max_skew_rate', -2.0),
            configs.ConfigValidationError,
            None,
        ),
    ],
)
def test_data_config_rejects_invalid_settings(mutator, exc_type, pattern):
    '''
    Given: A `DataConfig` mutated with an invalid geospatial setting.
    When: Validating `DataConfig`.
    Then: Fail fast with the expected validation exception.
    '''
    cfg = configs.DataConfig()
    mutator(cfg)
    with pytest.raises(exc_type, match=pattern):
        cfg.validate()


# ----- `ModelsConfig` validation contracts
def test_models_config_defaults_and_failures():
    '''
    Given: `ModelsConfig` with default and invalid body/conditioner/clamp.
    When: Reading properties and calling `validate()`.
    Then: Expose backbone/conditioner views and reject invalid configs.
    '''
    cfg = configs.ModelsConfig()
    cfg.validate()
    assert cfg.model_body == 'unet'
    assert cfg.bottleneck == 'conv'
    assert cfg.unet_backbone_config.body.body == 'unet'

    cfg.set_base_channel(64)
    assert cfg.model_body_registry['unet'].base_ch == 64

    cfg.conditioners = ['film', 'concat']
    assert set(cfg.conditioning_config) == {'film', 'concat'}

    bad_body = configs.ModelsConfig(model_body='invalid_body')
    with pytest.raises(ValueError, match='Invalid model body'):
        bad_body.validate()

    bad_cond = configs.ModelsConfig(conditioners=['non_existent'])
    with pytest.raises(ValueError, match='Invalid conditioner'):
        bad_cond.validate()

    bad_clamp = configs.ModelsConfig()
    bad_clamp.numeric_safety.clamp_range = (10.0, 1.0)
    with pytest.raises(ValueError, match='Invalid clamp'):
        bad_clamp.validate()


# ----- `SessionConfig` validation contracts
def test_session_config_modes_and_subsections():
    '''
    Given: `SessionConfig` in continuous, curriculum, and evaluate modes.
    When: Configuring options and calling `validate()`.
    Then: Enforce epoch, mode, optimizer, task, and evaluation rules.
    '''
    cont = configs.SessionConfig(seed=42)
    cont.orchestration.single_phase.num_epochs = 10
    cont.validate()
    assert cont.mode == 'continuous'
    assert cont.dataloader.patch_size == 128

    curr = configs.SessionConfig(mode='curriculum', seed=42)
    assert curr.orchestration.monitor.allow_early_stop is False
    with pytest.raises(ValueError, match='must not be "single"'):
        curr.validate()
    curr.orchestration.curriculum.schema = 'baseline'
    curr.orchestration.curriculum.baseline.phases[0].num_epochs = 10
    curr.validate()

    with pytest.raises(ValueError, match='Invalid mode: invalid_mode'):
        configs.SessionConfig(mode='invalid_mode', seed=42).validate()

    bad_loader = configs.SessionConfig(seed=42)
    bad_loader.dataloader.patch_size = -1
    with pytest.raises(configs.ConfigValidationError):
        bad_loader.dataloader.validate()

    bad_optim = configs.SessionConfig(seed=42)
    bad_optim.engine_optim.sched_cls = 'CosAnneal'
    bad_optim.engine_optim.sched_args = {}
    with pytest.raises(
        configs.ConfigValidationError,
        match='missing T_max for CosAnneal',
    ):
        bad_optim.engine_optim.validate()

    bad_task = configs.SessionConfig(seed=42)
    bad_task.engine_tasks.alpha_fn = 'invalid_fn'
    with pytest.raises(
        configs.ConfigValidationError,
        match='Invalid loss alpha function',
    ):
        bad_task.engine_tasks.validate()

    bad_phase = configs.SessionConfig(seed=42)
    bad_phase.orchestration.single_phase.start_epoch = 10
    bad_phase.orchestration.single_phase.num_epochs = 5
    with pytest.raises(configs.ConfigValidationError):
        bad_phase.orchestration.single_phase.validate()

    eval_cfg = configs.SessionConfig().evaluation
    eval_cfg.validate()
    eval_cfg.split = 'val'
    assert eval_cfg.valid_split == 'val'
    eval_cfg.split = 'invalid'
    with pytest.raises(configs.ConfigValidationError):
        eval_cfg.validate()


@pytest.mark.parametrize('bad_seed', [-1, True, False, '42', 1.5])
def test_session_config_seed_and_deterministic_validation(bad_seed):
    '''
    Given: `SessionConfig` with invalid seeds or deterministic flag.
    When: Validating in `'train'` vs `'evaluate'` mode.
    Then: Require valid non-negative int in train and allow `None` in eval.
    '''
    cfg = configs.SessionConfig(seed=bad_seed)
    cfg.orchestration.single_phase.num_epochs = 1
    with pytest.raises(configs.ConfigValidationError):
        cfg.validate(mode='train')
    with pytest.raises(configs.ConfigValidationError):
        cfg.validate(mode='evaluate')

    bad_det = configs.SessionConfig(
        seed=0,
        deterministic='yes',  # type: ignore[arg-type]
    )
    bad_det.orchestration.single_phase.num_epochs = 1
    with pytest.raises(configs.ConfigValidationError):
        bad_det.validate(mode='train')


# ----- `StudyConfig` validation contracts
def test_study_config_defaults_and_presets():
    '''
    Given: Default `StudyConfig` and registered `SWEEP_PRESETS`.
    When: Inspecting defaults and validating each preset.
    Then: Initialize search spaces and accept every registered preset.
    '''
    cfg = configs.StudyConfig()
    cfg.validate()
    assert cfg.optimization.base.learning_rate == (1e-5, 1e-1)
    assert cfg.optimization.optimizer.weight_decay == (1e-6, 1e-2)
    assert cfg.baseline.seeds == [42, 43, 44]
    assert cfg.sweep.selection_metric == 'iou'

    for preset_name in c.SWEEP_PRESETS:
        cfg.sweep.preset_name = preset_name
        cfg.sweep.validate()


@pytest.mark.parametrize(
    ('section', 'updates', 'exc_type'),
    [
        ('sweep', {'preset_name': 'non_existent_preset'}, configs.ConfigValidationError),
        ('sweep', {'selection_metric': 'accuracy'}, configs.ConfigValidationError),
        ('sweep', {'study_name': ''}, ValueError),
        ('sweep', {'inherit_baseline': 'yes'}, configs.ConfigValidationError),
        ('baseline', {'name': ''}, ValueError),
        ('baseline', {'seeds': [42, 42]}, configs.ConfigValidationError),
        ('baseline', {'selection_metric': 'accuracy'}, configs.ConfigValidationError),
        (
            'baseline',
            {'evaluation_metrics': ['iou', 'iou']},
            configs.ConfigValidationError,
        ),
        (
            'baseline',
            {'representative_policy': 'worst_seed'},
            configs.ConfigValidationError,
        ),
        ('baseline', {'comparison_class': 'experimental'}, configs.ConfigValidationError),
        ('baseline', {'source_trial_number': 2}, configs.ConfigValidationError),
        (
            'baseline',
            {'source_sweep_study': 's1', 'source_trial_number': -1},
            configs.ConfigValidationError,
        ),
    ],
)
def test_study_config_rejects_invalid_baseline_and_sweep_fields(
    section: str,
    updates: dict,
    exc_type: type[Exception],
):
    '''
    Given: `StudyConfig` with invalid baseline or sweep linkage fields.
    When: Calling `validate()` on the modified section.
    Then: Fail fast with the expected validation exception.
    '''
    cfg = configs.StudyConfig()
    target = getattr(cfg, section)
    for key, val in updates.items():
        setattr(target, key, val)
    with pytest.raises(exc_type):
        target.validate()
