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

'''Unit tests for study sweep Optuna objective builder.'''

# standard imports
import pathlib
import types
# third-party imports
import omegaconf
import optuna
import pytest
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.core as core
import landseg.session as session
import landseg.study.sweep.objectives as objectives_mod


# ----- `make_objective` tests
def test_make_objective_records_trial_run_folder(tmp_path):
    '''
    Given: A runner yielding a step in an existing trial run directory.
    When: Running Optuna `study.optimize` over `make_objective`.
    Then: Record `run_folder`, `selection_metric`, and final value.
    '''
    trial_run = tmp_path / 'results' / 'run_0001'
    trial_run.mkdir(parents=True)
    step_results_fp = trial_run / 'step_results.json'

    fake_step = types.SimpleNamespace(
        val_metrics_value=0.77,
        epoch_in_phase=1,
        as_dict={'epoch_in_phase': 1},
    )

    def builder(_cfg):
        def runner():
            _write_trial_catalog(trial_run, metric=0.77)
            yield fake_step
        return step_results_fp, runner

    cfg = omegaconf.OmegaConf.to_object(
        omegaconf.OmegaConf.structured(configs.RootConfig)
    )
    assert isinstance(cfg, configs.RootConfig)
    obj = objectives_mod.make_objective(builder, cfg)
    study = optuna.create_study(direction='maximize')
    study.optimize(obj, n_trials=1)

    assert study.trials[0].user_attrs['run_folder'] == str(trial_run)
    assert study.trials[0].user_attrs['selection_metric'] == 'iou'
    assert study.trials[0].value == pytest.approx(0.77)
    assert step_results_fp.is_file()
    persisted = pathlib.Path(step_results_fp).read_text(encoding='utf-8')
    assert '"schema_id": "step_results/v0.1.0"' in persisted
    assert '"status": "COMPLETED"' in persisted


def test_make_objective_skips_missing_run_folder(tmp_path):
    '''
    Given: A runner builder whose step_results parent is not an
        initialized directory before runner execution begins.
    When: Running `make_objective` directly on a missing run directory.
    Then: Complete optimization once runner materializes its catalog.
    '''
    missing_parent = tmp_path / 'missing_parent'
    step_results_fp = missing_parent / 'step_results.json'

    class FakeTrial:
        '''Minimal Optuna-like trial stub without filesystem hooks.'''

        def __init__(self):
            self.number = 0
            self.params: dict[str, object] = {}
            self.user_attrs: dict[str, object] = {}
            self.reports: list[tuple[float, int]] = []

        def suggest_float(self, name, low, high, **_kw):
            '''Return midpoint float parameter.'''
            val = float((low + high) / 2.0)
            self.params[name] = val
            return val

        def suggest_int(self, name, low, high, **_kw):
            '''Return lower-bound int parameter.'''
            _ = high
            self.params[name] = int(low)
            return int(low)

        def suggest_categorical(self, name, choices):
            '''Return first categorical choice.'''
            val = list(choices)[0]
            self.params[name] = val
            return val

        def report(self, value: float, step: int):
            '''Record reported intermediate metric.'''
            self.reports.append((value, step))

        def should_prune(self) -> bool:
            '''Never prune synthetic trial.'''
            return False

        def set_user_attr(self, key: str, value: object):
            '''Store user attribute.'''
            self.user_attrs[key] = value

    def builder(_cfg):
        def runner():
            _write_trial_catalog(missing_parent, metric=0.66)
            yield _make_step(epoch=1, value=0.66)
        return step_results_fp, runner

    cfg = omegaconf.OmegaConf.to_object(
        omegaconf.OmegaConf.structured(configs.RootConfig)
    )
    assert isinstance(cfg, configs.RootConfig)
    obj = objectives_mod.make_objective(builder, cfg)
    trial = FakeTrial()
    score = obj(trial)  # type: ignore[arg-type]
    assert score == pytest.approx(0.66)
    assert trial.user_attrs['run_folder'] == str(missing_parent)
    assert trial.user_attrs['selection_metric'] == 'iou'


def test_make_objective_returns_catalog_final_metric_not_last_step(tmp_path):
    '''
    Given: A trial where epoch 1 hits best metric 0.85 and epoch 2 drops
        to 0.62, with `study.sweep.selection_metric` set to `'gem'`.
    When: Running Optuna `study.optimize` over `make_objective`.
    Then: Report steps in order, sync `monitor.metric_name`, record
        `selection_metric`, and return `0.85` from catalog.final.
    '''
    trial_run = tmp_path / 'results' / 'run_0001'
    trial_run.mkdir(parents=True)
    step_results_fp = trial_run / 'step_results.json'
    seen_monitor_metric: list[str] = []

    def builder(trial_cfg: configs.RootConfig):
        seen_monitor_metric.append(
            trial_cfg.session.orchestration.monitor.metric_name
        )

        def runner():
            run = artifacts.SessionPaths.from_run_folder(
                trial_run
            ).init_pipeline_folders()
            best_pt = run.best_checkpoint('cont_epoch')
            last_pt = run.last_checkpoint('cont_epoch')
            best_pt.write_bytes(b'best-e1')
            last_pt.write_bytes(b'last-e1')
            cat = session.CheckpointCatalog(run=run)
            cat.record_save(
                'cont',
                last_fpath=last_pt,
                epoch=1,
                best_fpath=best_pt,
                metric=0.85,
            )
            yield _make_step(epoch=1, value=0.85, is_end=False)

            last_pt.write_bytes(b'last-e2')
            cat.record_save(
                'cont',
                last_fpath=last_pt,
                epoch=2,
                best_fpath=None,
                metric=0.62,
            )
            cat.mark_phase_completed('cont')
            cat.persist()
            yield _make_step(epoch=2, value=0.62, is_end=True)

        return step_results_fp, runner

    cfg = omegaconf.OmegaConf.to_object(
        omegaconf.OmegaConf.structured(configs.RootConfig)
    )
    assert isinstance(cfg, configs.RootConfig)
    cfg.study.sweep.selection_metric = 'gem'
    obj = objectives_mod.make_objective(builder, cfg)
    study = optuna.create_study(direction='maximize')
    study.optimize(obj, n_trials=1)

    assert seen_monitor_metric == ['gem']
    assert study.trials[0].user_attrs['selection_metric'] == 'gem'
    assert study.trials[0].value == pytest.approx(0.85)
    assert study.trials[0].intermediate_values == {1: 0.85, 2: 0.62}


def test_make_objective_raises_when_catalog_has_no_best_checkpoint(tmp_path):
    '''
    Given: A completed trial whose `CheckpointCatalog` recorded no best
        checkpoint (`best_fpath=None`, `-inf` sanitized to `None`).
    When: Resolving the final trial value in `make_objective`.
    Then: Raise `ArtifactError` instead of falling back to last step.
    '''
    trial_run = tmp_path / 'results' / 'run_0001'
    trial_run.mkdir(parents=True)
    step_results_fp = trial_run / 'step_results.json'

    def builder(_cfg):
        def runner():
            _write_trial_catalog(
                trial_run,
                metric=-float('inf'),
                with_best=False,
            )
            yield _make_step(epoch=1, value=0.5)
        return step_results_fp, runner

    cfg = omegaconf.OmegaConf.to_object(
        omegaconf.OmegaConf.structured(configs.RootConfig)
    )
    assert isinstance(cfg, configs.RootConfig)
    obj = objectives_mod.make_objective(builder, cfg)
    study = optuna.create_study(direction='maximize')
    with pytest.raises(artifacts.ArtifactError):
        study.optimize(obj, n_trials=1)


# ----- private helpers
def _write_trial_catalog(
    run_dir: pathlib.Path,
    metric: float,
    *,
    last_epoch: int = 1,
    with_best: bool = True,
) -> None:
    '''Persist a synthetic `CheckpointCatalog` inside `run_dir`.'''
    run_dir.mkdir(parents=True, exist_ok=True)
    run = artifacts.SessionPaths.from_run_folder(
        run_dir
    ).init_pipeline_folders()
    last_pt = run.last_checkpoint('cont_epoch')
    last_pt.write_bytes(b'last')
    best_pt: pathlib.Path | None = None
    if with_best:
        best_pt = run.best_checkpoint('cont_epoch')
        best_pt.write_bytes(b'best')

    cat = session.CheckpointCatalog(run=run)
    cat.record_save(
        'cont',
        last_fpath=last_pt,
        epoch=last_epoch,
        best_fpath=best_pt,
        metric=metric,
    )
    cat.mark_phase_completed('cont')
    cat.persist()


def _make_step(epoch: int, value: float, *, is_end: bool = True):
    '''Create a minimal `SessionStepSummary` object for objective tests.'''
    return core.SessionStepSummary(
        phase_name='p',
        phase_index=0,
        phase_max_epoch=2,
        epoch_in_phase=epoch,
        global_epoch=epoch,
        is_phase_end=is_end,
        is_run_end=is_end,
        stop_reason=None,
        val_metrics_name='iou',
        val_metrics_value=value,
        best_value_so_far=value,
        best_epoch_so_far=epoch,
        is_best_epoch=True,
        raw_metrics=core.SessionStepResults(),
    )
