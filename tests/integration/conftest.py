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

'''Shared fixtures for `tests/integration/` workflows.'''

# standard imports
import pathlib
import typing
# third-party imports
import omegaconf
import pytest
# local imports
import landseg.adapters.api as api
import landseg.configs as configs
import landseg.execution as execution
import landseg.runtime as runtime


def _sync_parallel_run(_self, jobs, desc=None):
    '''Run executor jobs in-process cleanly across sandboxes.'''
    _ = desc
    return [fn(*args, **kwargs) for fn, args, kwargs in jobs]


def _build_etl_root_config(
    root: pathlib.Path,
    dummy_data_paths: typing.Any,
    *,
    rebuild_ingest: bool = True,
    exp_root: pathlib.Path | None = None,
) -> configs.RootConfig:
    '''Construct an isolated ETL `RootConfig` rooted at `root`.'''
    schema = omegaconf.OmegaConf.structured(configs.RootConfig)
    schema.execution.exp_root = str(exp_root or (root / 'exp'))
    schema.execution.verbosity = 'silent'

    grid_cfg = schema.data.world_grid
    grid_cfg.mode = 'ref'
    grid_cfg.output_dpath = str(root / 'world_grids')
    grid_cfg.ref_fpath = dummy_data_paths.extent
    grid_cfg.tile_size = (256, 256)
    grid_cfg.tile_stride = (128, 128)

    harm_cfg = schema.data.harmonization
    harm_cfg.dataset_manifest = dummy_data_paths.manifest
    harm_cfg.output_dpath = str(root / 'harmonized')

    ingest_cfg = schema.data.ingestion
    ingest_cfg.output_dpath = str(root / 'ingested_data')
    ingest_cfg.rebuild = rebuild_ingest

    prep_cfg = schema.data.preparation
    prep_cfg.output_dpath = str(root / 'prepared_data')
    prep_cfg.rebuild = True
    prep_cfg.datasetview.valid_pxs = {'image': 0.05}
    prep_cfg.datasetview.focal_target = None
    prep_cfg.partition.val_ratio = 0.2
    prep_cfg.partition.test_ratio = 0.1
    prep_cfg.partition.buffer_step = 1
    prep_cfg.scoring.reward = {0: 1.0}
    prep_cfg.scoring.alpha = 1.0
    prep_cfg.scoring.beta = 0.5
    prep_cfg.hydration.max_skew_rate = 1.5

    return typing.cast(
        configs.RootConfig,
        omegaconf.OmegaConf.to_object(schema),
    )


# ----- session & execution fixtures
@pytest.fixture(scope='session', autouse=True)
def ensure_canonical_dummy_data(dummy_data_paths):
    '''Ensure isolated session-scoped synthetic dummy dataset exists.'''
    return dummy_data_paths


@pytest.fixture(autouse=True)
def synchronous_parallel_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    '''Force `ParallelExecutor` jobs in-process cleanly across sandboxes.'''
    monkeypatch.setattr(runtime.ParallelExecutor, 'run', _sync_parallel_run)


# ----- shared integration config and dataset builders
@pytest.fixture
def etl_config_factory(dummy_data_paths):
    '''Return factory building isolated ETL `RootConfig` objects.'''
    def _build(
        root: pathlib.Path,
        *,
        rebuild_ingest: bool = True,
        exp_root: pathlib.Path | None = None,
    ) -> configs.RootConfig:
        return _build_etl_root_config(
            root,
            dummy_data_paths,
            rebuild_ingest=rebuild_ingest,
            exp_root=exp_root,
        )
    return _build


@pytest.fixture
def prepared_dummy_dataset(dummy_data_paths):
    '''Return factory executing full ETL into `root / prepared_data`.'''
    def _prepare(root: pathlib.Path) -> pathlib.Path:
        cfg = _build_etl_root_config(
            root,
            dummy_data_paths,
            exp_root=root / 'etl_exp',
        )
        for cmd in (
            'world-grid',
            'data-harmonize',
            'data-ingest',
            'data-prepare',
        ):
            cfg.command = cmd
            execution.execute_command(cfg)
        return root / 'prepared_data'
    return _prepare


@pytest.fixture
def cpu_baseline_config_factory():
    '''Return factory building fast CPU `study-baseline` RootConfigs.'''
    def _build(
        *,
        exp_root: pathlib.Path,
        prep_root: pathlib.Path,
        baseline_name: str,
        seeds: list[int],
        mlflow_uri: str | None = None,
    ) -> configs.RootConfig:
        builder = api.StudyBaselineConfigurator(
            experiment_root=exp_root,
            upstream_dpath=prep_root,
            deterministic=True,
        )
        builder.set_baseline(
            baseline_name,
            seeds=seeds,
            comparison_class='data_baseline',
            allow_dirty=True,
        )
        builder.set_model(body='unet', bottleneck='conv', base_channel=4)
        builder.set_data_loading(batch_size=2, patch_size=16)
        builder.set_runtime(
            max_epochs=1,
            active_heads=None,
            patience_epoch=None,
            track_heads=None,
        )
        builder.set_device('cpu')
        if mlflow_uri is not None:
            builder.set_trackers(['mlflow'], tracking_uri=mlflow_uri)

        root = builder.running_root_config
        root.execution.verbosity = 'silent'
        root.session.engine.engine_exec.use_amp = False
        return root
    return _build
