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

'''Boundary unit tests for `landseg.adapters`.'''

# standard imports
import pathlib
import subprocess
import sys
# third-party imports
import hydra
import hydra.core.global_hydra
import omegaconf
import pytest
# local imports
import landseg.adapters.api as api
import landseg.adapters.cli as cli
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution as execution


_ALL_COMMANDS = (
    'world-grid',
    'data-harmonize',
    'data-ingest',
    'data-prepare',
    'diagnose-overfit',
    'model-evaluate',
    'model-train',
    'study-analysis',
    'study-baseline',
    'study-sweep',
    'e2e-intake',
    'e2e-experiment',
    'preflight',
    'default',
)

_TRACKED_RECIPES = tuple(
    cmd for cmd in _ALL_COMMANDS if cmd not in {'preflight', 'default'}
)


# ----- lazy namespace isolation tests
def test_importing_adapters_api_does_not_load_cli_or_hydra():
    '''
    Given: A fresh Python interpreter.
    When: Importing `landseg.adapters.api`.
    Then: Neither `landseg.adapters.cli` nor `hydra` is imported.
    '''
    probe = (
        'import sys; '
        'import landseg.adapters.api as api; '
        'assert hasattr(api, "run"); '
        'assert "landseg.adapters.cli" not in sys.modules; '
        'assert "hydra" not in sys.modules'
    )
    res = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_importing_adapters_cli_does_not_load_api():
    '''
    Given: A fresh Python interpreter.
    When: Importing `landseg.adapters.cli`.
    Then: `landseg.adapters.api` is not imported eagerly.
    '''
    probe = (
        'import sys; '
        'import landseg.adapters.cli as cli; '
        'assert hasattr(cli, "main"); '
        'assert "landseg.adapters.api" not in sys.modules'
    )
    res = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_study_configurators_do_not_import_optuna_or_study():
    '''
    Given: A fresh Python interpreter importing `landseg.adapters.api`.
    When: Instantiating `StudySweepConfigurator` and
        `StudyBaselineConfigurator`.
    Then: Neither `optuna` nor `landseg.study` is imported.
    '''
    probe = (
        'import sys; '
        'import landseg.adapters.api as api; '
        'sweep = api.StudySweepConfigurator(); '
        'sweep.set_sweep("s", "base", 1); '
        'base = api.StudyBaselineConfigurator(); '
        'base.set_baseline("b", seeds=[1, 2, 3]); '
        'assert "optuna" not in sys.modules; '
        'assert "landseg.study" not in sys.modules'
    )
    res = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


# ----- programmatic API facade tests
def test_api_run_delegates_and_propagates_errors(tmp_path, monkeypatch):
    '''
    Given: A `RootConfig` and stubbed `execution.execute_command`.
    When: Calling `api.run` on normal return, interrupt, and error.
    Then: Return command output or re-raise interrupt/error cleanly.
    '''
    monkeypatch.chdir(tmp_path)
    cfg = configs.RootConfig(command='data-harmonize')
    seen: list[configs.RootConfig] = []
    monkeypatch.setattr(
        execution,
        'execute_command',
        lambda root: seen.append(root) or {'status': 'SUCCESS'},
    )
    assert api.run(cfg) == {'status': 'SUCCESS'}
    assert seen == [cfg]

    def _interrupt(_root):
        raise KeyboardInterrupt()

    monkeypatch.setattr(execution, 'execute_command', _interrupt)
    with pytest.raises(KeyboardInterrupt):
        api.run(cfg)

    def _boom(_root):
        raise RuntimeError('Pipeline failed')

    monkeypatch.setattr(execution, 'execute_command', _boom)
    with pytest.raises(RuntimeError, match='Pipeline failed'):
        api.run(cfg)


def test_api_run_preflight_delegates_explicit_string_and_inferred(
    monkeypatch,
):
    '''
    Given: Explicit target, string target, and command-inferred configs.
    When: Calling `api.run_preflight`.
    Then: Delegate resolved target and strict flag to `execution`.
    '''
    calls: list[tuple[configs.RootConfig, str | None, object]] = []
    monkeypatch.setattr(
        execution,
        'run_preflight',
        lambda *, root_config, target=None, exp_root=None: (
            calls.append((root_config, target, exp_root)) or 'report'
        ),
    )

    cfg = configs.RootConfig(command='model-train')
    assert api.run_preflight(cfg, target='model-train', strict=True) == 'report'
    assert cfg.execution.preflight_strict_mode is True
    assert calls[-1] == (cfg, 'model-train', None)

    assert api.run_preflight('model-train') == 'report'
    assert calls[-1][1] == 'model-train'

    inferred = configs.RootConfig(command='data-harmonize')
    assert api.run_preflight(inferred) == 'report'
    assert calls[-1] == (inferred, 'data-harmonize', None)


# ----- API configurator fluent builder tests
def test_geopipe_and_training_configurators_fluent_builders(
    tmp_path,
    monkeypatch,
):
    '''
    Given: Geopipe and training parameters under `experiment_root`.
    When: Chaining fluent `.set_*()` builders and `.preflight()`.
    Then: Populate `RootConfig` sections cleanly and validate seed rules.
    '''
    ref_tif = tmp_path / 'ref.tif'
    ref_tif.write_text('ref', encoding='utf-8')
    manifest_json = tmp_path / 'manifest.json'
    manifest_json.write_text('[]', encoding='utf-8')

    wg = api.WorldGridConfigurator(experiment_root=str(tmp_path))
    wg.set_grid(
        tile_size=256,
        tile_stride=128,
        crs='EPSG:3161',
        reference_raster=str(ref_tif),
    ).set_output(output_dpath=str(tmp_path / 'world_grids'))
    assert wg.running_root_config.command == 'world-grid'
    assert wg.running_root_config.data.world_grid.tile_size == (256, 256)

    seen_pre: list[tuple[configs.RootConfig, str | None, object]] = []
    monkeypatch.setattr(
        execution,
        'run_preflight',
        lambda *, root_config, target=None, exp_root=None: (
            seen_pre.append((root_config, target, exp_root)) or 'ok'
        ),
    )
    assert wg.preflight(strict=True) == 'ok'
    assert seen_pre[0][1] == 'world-grid'
    assert seen_pre[0][0].execution.preflight_strict_mode is True

    dh = api.DataHarmonizationConfigurator(experiment_root=str(tmp_path))
    dh.set_grid(tile_size=512, tile_stride=64).set_dataset_manifest(
        dataset_manifest=str(manifest_json)
    ).set_resampling(
        continuous='bilinear',
        categorical='nearest',
    )
    dh_manifest = dh.running_root_config.data.harmonization.dataset_manifest
    assert dh_manifest == str(manifest_json)

    di = api.DataIngestionConfigurator(experiment_root=str(tmp_path))
    di.set_rebuild(rebuild=True).set_harmonization_run(target=1).set_feature_engineering(
        add_topo=['slope'],
        add_spectral=['ndvi'],
    ).set_collision_policy('overwrite')
    assert di.running_root_config.data.ingestion.rebuild is True
    policy = di.running_root_config.data.ingestion.datablocks.collision_policy
    assert policy == 'overwrite'

    dp = api.DataPreparationConfigurator(experiment_root=str(tmp_path))
    dp.set_features(features={'s2': 'rgb'}).set_targets(
        targets={'lc': 'binary'}
    ).set_partition(
        validation_blocks_ratio=0.15,
        test_holdout_blocks_ratio=0.05,
    ).set_oversampling(
        target_head='lc',
        reward_classes={1: 2.0},
    ).set_rebuild(
        rebuild=True
    )
    assert dp.running_root_config.data.preparation.partition.val_ratio == 0.15
    assert dp.running_root_config.data.preparation.rebuild is True

    unseeded = api.TrainingSessionConfigurator(
        experiment_root=tmp_path
    ).set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    )
    with pytest.raises(configs.ConfigValidationError, match='session.seed'):
        _ = unseeded.running_root_config

    ts = api.TrainingSessionConfigurator(
        experiment_root=tmp_path,
        seed=99,
        deterministic=True,
    ).set_model(
        body='unet',
        bottleneck='conv',
        base_channel=64,
    ).set_optimization(
        optimizer='AdamW',
        learning_rate=1e-3,
        weight_decay=1e-4,
        scheduler='CosAnneal',
    ).set_data_loading(
        batch_size=16,
        patch_size=256,
    ).set_domain_source(
        category_domain='dom_1',
        continuous_domain=None,
    ).set_tasks(
        logit_adjust_alpha=0.5,
        exclude_classes={'lc': [255]},
        loss_weights={'ce': 1.0},
        head_weights={'lc': 1.0},
    ).set_runtime(
        max_epochs=10,
        active_heads=['lc'],
        patience_epoch=5,
        track_heads={'lc': 1.0},
    )
    root = ts.running_root_config
    assert root.session.seed == 99
    assert root.session.deterministic is True
    assert root.models.model_body_registry['unet'].base_ch == 64


def test_decoupled_and_e2e_configurator_paths(tmp_path):
    '''
    Given: Explicit stage directories vs unified `experiment_root`.
    When: Instantiating configurators via direct init or
        `from_experiment_root`.
    Then: Wire explicit paths in decoupled mode and canonical subdirs
        under `experiment_root`.
    '''
    grid_out = tmp_path / 'grids'
    harm_out = tmp_path / 'harmonized'
    results_out = tmp_path / 'results'
    prep_out = tmp_path / 'prepared'
    prep_out.mkdir()

    wg_dec = api.WorldGridConfigurator(output_dpath=grid_out)
    assert wg_dec.running_root_config.data.world_grid.output_dpath == str(grid_out)

    dh_dec = api.DataHarmonizationConfigurator(
        output_dpath=harm_out,
        upstream_dpath=grid_out,
    )
    assert dh_dec.running_root_config.data.world_grid.output_dpath == str(grid_out)

    ts_dec = api.TrainingSessionConfigurator(
        output_dpath=results_out,
        upstream_dpath=prep_out,
    ).set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_seed(42)
    assert ts_dec.running_root_config.session.output_dpath == str(results_out)
    prep_out_val = ts_dec.running_root_config.data.preparation.output_dpath
    assert prep_out_val == str(prep_out)

    exp = tmp_path / 'my_exp'
    wg_e2e = api.WorldGridConfigurator.from_experiment_root(exp)
    wg_out = wg_e2e.running_root_config.data.world_grid.output_dpath
    assert wg_out == str(exp / 'artifacts' / 'world_grids')
    ts_e2e = api.TrainingSessionConfigurator.from_experiment_root(exp)
    ts_e2e.set_output(tmp_path / 'custom_res').set_upstream(
        tmp_path / 'custom_prep'
    ).set_runtime(
        max_epochs=1,
        active_heads=None,
        patience_epoch=None,
        track_heads=None,
    ).set_seed(42)
    res_out = ts_e2e.running_root_config.session.output_dpath
    assert res_out == str(tmp_path / 'custom_res')


def test_study_sweep_and_baseline_configurators_and_linkage(tmp_path):
    '''
    Given: `StudyBaselineConfigurator` and `StudySweepConfigurator` plus a
        persisted catalog entry.
    When: Configuring curriculum, presets, `from_baseline_entry`, and
        `set_sweep_source`.
    Then: Enforce validation, hydrate baseline settings without clobbering
        fluent overrides, and link promotion metadata.
    '''
    exp_root = tmp_path / 'exp_study'
    art = artifacts.ArtifactPaths.from_exp_root(exp_root)
    art.catalog.init_folders()
    art.data_preparation.root.mkdir(parents=True, exist_ok=True)
    art.session.root.mkdir(parents=True, exist_ok=True)

    curric_builder = api.StudyBaselineConfigurator(
        experiment_root=tmp_path / 'curric',
    ).set_session_mode('curriculum')
    curric_builder.cfg.session.orchestration.curriculum.baseline.phases[
        0
    ].num_epochs = 2
    curric_cfg = curric_builder.running_root_config
    assert curric_cfg.session.mode == 'curriculum'
    assert curric_cfg.session.orchestration.monitor.allow_early_stop is False

    base_cfg = api.StudyBaselineConfigurator(
        experiment_root=exp_root,
        deterministic=True,
    ).set_baseline(
        'unetpp_base',
        seeds=[42, 43],
        allow_dirty=True,
    ).set_model(
        body='unetpp',
        bottleneck='conv',
        base_channel=32,
    ).set_optimization(
        optimizer='AdamW',
        learning_rate=1e-3,
        weight_decay=1e-4,
        scheduler='CosAnneal',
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
        'resolved_config': base_cfg.as_dict,
    })

    sweep_builder = api.StudySweepConfigurator.from_baseline_entry(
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
    ).set_sweep(
        'my_study',
        'quick',
        25,
        direction='minimize',
    )

    sweep_root = sweep_builder.running_root_config
    assert sweep_root.study.sweep.baseline_entry_id == 'entry_a1'
    assert sweep_root.study.sweep.study_name == 'my_study'
    assert sweep_root.models.model_body == 'unetpp'
    assert sweep_root.session.seed == 44
    assert sweep_root.session.dataloader.batch_size == 32

    with pytest.raises(ValueError, match='Unknown preset'):
        sweep_builder.set_sweep('my_study', 'unknown_preset', 10)
    sweep_builder.cfg.study.sweep.preset_name = 'unknown_preset'
    with pytest.raises(configs.ConfigValidationError):
        _ = sweep_builder.running_root_config

    promo_cfg = api.StudyBaselineConfigurator(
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
    ).running_root_config
    assert promo_cfg.study.baseline.source_sweep_study == 'quick_s1'
    assert promo_cfg.study.baseline.source_trial_number == 2
    assert promo_cfg.study.baseline.use_trial_schedule is True


# ----- CLI smoke & resolver tests
def test_cli_help_smoke():
    '''
    Given: CLI module entrypoint invoked in a subprocess.
    When: Running with `--help`.
    Then: Exit cleanly and display schema usage text.
    '''
    res = subprocess.run(
        [sys.executable, '-m', 'landseg.adapters.cli.cli', '--help'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert 'Config' in res.stdout
    assert 'command:' in res.stdout


def test_resolve_configs_recipes_and_custom_dirs(tmp_path):
    '''
    Given: Structured `DictConfig` inputs targeting default, command, and
        custom recipe directories.
    When: Calling `cli.resolve_configs`.
    Then: Apply command recipes, custom `recipe_dir`, and raise on missing.
    '''
    cfg_dict = omegaconf.OmegaConf.create({
        'session': {
            'orchestration': {
                'curriculum': {'single': {'phases': [{'num_epochs': 5}]}},
            },
        },
    })
    resolved_base = cli.resolve_configs(config=cfg_dict)
    assert resolved_base.session.orchestration.single_phase.num_epochs == 5

    overfit = cli.resolve_configs(
        config=omegaconf.OmegaConf.create({'command': 'diagnose-overfit'})
    )
    assert overfit.session.engine_exec.use_amp is False
    assert overfit.session.engine_optim.lr == 1e-3

    harm = cli.resolve_configs(
        config=omegaconf.OmegaConf.create({'command': 'data-harmonize'})
    )
    assert harm.data.world_grid.output_dpath == './experiment/artifacts/world_grids'

    with pytest.raises(FileNotFoundError, match='Tracked recipe not found'):
        cli.resolve_configs(
            config=omegaconf.OmegaConf.create({'command': 'non-existent-cmd'})
        )

    mock_ref = tmp_path / 'mock_ref.tif'
    mock_ref.write_text('dummy', encoding='utf-8')
    (tmp_path / 'world_grid.yaml').write_text(
        'data:\n'
        '  world_grid:\n'
        f'    ref_fpath: {mock_ref.as_posix()}\n'
        '    tile_size: [512, 512]\n'
        '    tile_stride: [256, 256]\n',
        encoding='utf-8',
    )
    custom = cli.resolve_configs(config=omegaconf.OmegaConf.create({
        'command': 'world-grid',
        'execution': {'recipe_dir': str(tmp_path)},
    }))
    assert custom.data.world_grid.tile_size == [512, 512]

    with pytest.raises(FileNotFoundError, match='Tracked recipe not found'):
        cli.resolve_configs(config=omegaconf.OmegaConf.create({
            'command': 'world-grid',
            'execution': {'recipe_dir': str(tmp_path / 'missing')},
        }))


@pytest.mark.parametrize('cmd', _TRACKED_RECIPES)
def test_all_tracked_recipes_resolve_and_validate(cmd: str):
    '''
    Given: Each tracked command recipe.
    When: Calling `cli.resolve_configs`.
    Then: Resolve and validate cleanly without errors.
    '''
    ckpt_dir = pathlib.Path('./experiment/results/checkpoints')
    ckpt_file = ckpt_dir / 'best_model.pth'
    created = False
    if cmd == 'model-evaluate' and not ckpt_file.exists():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file.write_text('dummy', encoding='utf-8')
        created = True
    try:
        root = cli.resolve_configs(
            config=omegaconf.OmegaConf.create({'command': cmd})
        )
        assert root.command == cmd
    finally:
        if created and ckpt_file.exists():
            ckpt_file.unlink()


@pytest.mark.parametrize('cmd', _ALL_COMMANDS)
def test_hydra_composed_commands_resolve_without_exp_root(cmd: str):
    '''
    Given: The packaged Hydra config tree and a command override.
    When: Composing and resolving via `cli.resolve_configs`.
    Then: Resolve every command with `execution.exp_root` unset.
    '''
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    with hydra.initialize(
        version_base='1.3',
        config_path='pkg://landseg/configs/hydra',
    ):
        cfg = hydra.compose(config_name='config', overrides=[f'command={cmd}'])
        root = cli.resolve_configs(cfg)

    assert root.command == cmd
    assert root.execution.exp_root is None
    hydra.core.global_hydra.GlobalHydra.instance().clear()
