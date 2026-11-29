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

'''Unit tests for interactive notebook widgets and session safety.'''

# standard imports
import json
import pathlib
# third-party imports
import pytest
# local imports
import landseg.adapters.api as api
import landseg.runtime.interactive as interactive


# Helper fake classes for testing Databricks widgets
class _FakeWidgets:
    '''Minimal fake Databricks widgets stub for testing.'''

    def __init__(self, store: dict[str, str] | None = None):
        self._store = dict(store) if store else {}

    def text(self, name: str, default: str, label: str = ''):
        _ = label
        if name not in self._store:
            self._store[name] = str(default)

    def dropdown(
        self,
        name: str,
        default: str,
        choices: list[str],
        label: str = '',
    ):
        _ = choices, label
        if name not in self._store:
            self._store[name] = str(default)

    def combobox(
        self,
        name: str,
        default: str,
        choices: list[str],
        label: str = '',
    ):
        _ = choices, label
        if name not in self._store:
            self._store[name] = str(default)

    def multiselect(
        self,
        name: str,
        default: str,
        choices: list[str],
        label: str = '',
    ):
        _ = choices, label
        if name not in self._store:
            self._store[name] = str(default)

    def get(self, name: str) -> str:
        if name in self._store:
            return self._store[name]
        raise KeyError(name)

    def get_val(self, name: str) -> str | None:
        return self._store.get(name)

    def remove(self, name: str):
        self._store.pop(name, None)

    def removeAll(self):
        self._store.clear()


class _FakeDbutils:
    '''Minimal fake Databricks `dbutils` stub for testing.'''

    def __init__(self, initial: dict[str, str] | None = None):
        self.widgets = _FakeWidgets(initial)


def _create_fake_dbutils(
    initial: dict[str, str] | None = None,
) -> _FakeDbutils:
    '''Build a fake `dbutils` instance with initial widget values.'''
    return _FakeDbutils(initial)


# ----- `NotebookWidgets` tests
def test_notebook_widgets_fallback_types(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    '''
    Given: NotebookWidgets initialized without dbutils.
    When: Declaring text, int, float, bool, dropdown, and path widgets.
    Then: Accurately parses and returns typed default values.
    '''
    monkeypatch.delenv('LANDSEG_BATCH_SIZE', raising=False)
    widgets = interactive.NotebookWidgets()
    assert not widgets.has_dbutils

    text_val = widgets.text('exp_name', 'run_01')
    int_val = widgets.int('batch_size', 16)
    float_val = widgets.float('lr', 1e-4)
    bool_val = widgets.boolean('use_amp', True)
    choice_val = widgets.dropdown(
        'model',
        default='unet',
        choices=['unet', 'unetpp'],
    )
    combo_val = widgets.combobox(
        'backbone',
        default='resnet50',
        choices=['resnet34', 'resnet50'],
    )
    multi_val = widgets.multiselect(
        'bands',
        default='blue, green, red',
        choices=['blue', 'green', 'red', 'nir'],
    )
    path_val = widgets.path('out_dir', tmp_path / 'out')

    assert text_val == 'run_01'
    assert int_val == 16
    assert float_val == 0.0001
    assert bool_val is True
    assert choice_val == 'unet'
    assert combo_val == 'resnet50'
    assert multi_val == ['blue', 'green', 'red']
    assert path_val == tmp_path / 'out'

    as_dict = widgets.to_dict()
    assert as_dict['batch_size'] == 16
    assert as_dict['exp_name'] == 'run_01'


def test_notebook_widgets_env_override(monkeypatch: pytest.MonkeyPatch):
    '''
    Given: Environment variable override for a widget key.
    When: Defining widget without dbutils.
    Then: Uses the environment variable override.
    '''
    monkeypatch.setenv('LANDSEG_DEVICE', 'cuda:1')
    widgets = interactive.NotebookWidgets()
    val = widgets.dropdown(
        'device',
        default='cpu',
        choices=['cpu', 'cuda', 'cuda:1'],
    )
    assert val == 'cuda:1'


def test_notebook_widgets_with_dbutils():
    '''
    Given: Active dbutils simulation.
    When: Defining and querying widgets.
    Then: Dispatches to dbutils.widgets and returns retrieved values.
    '''
    fake_db = _create_fake_dbutils({
        'batch_size': '32',
        'is_eval': 'false',
    })
    widgets = interactive.NotebookWidgets(dbutils=fake_db)
    assert widgets.has_dbutils

    int_val = widgets.int('batch_size', default=16)
    bool_val = widgets.boolean('is_eval', default=True)

    assert int_val == 32
    assert bool_val is False

    widgets.remove('batch_size')
    assert fake_db.widgets.get_val('batch_size') is None


# ----- `require_widget` tests
def test_require_widget_raises_on_missing(monkeypatch: pytest.MonkeyPatch):
    '''
    Given: Unset required widget and no environment variable.
    When: Calling require_widget.
    Then: Raises MissingRequiredInputError with actionable message.
    '''
    monkeypatch.delenv('LANDSEG_OUTPUT_ROOT', raising=False)
    monkeypatch.delenv('OUTPUT_ROOT', raising=False)
    widgets = interactive.NotebookWidgets()
    widgets.remove_all()

    with pytest.raises(interactive.MissingRequiredInputError) as exc_info:
        interactive.require_widget('output_root', widgets=widgets)

    assert 'output_root' in str(exc_info.value)


def test_require_widget_succeeds_with_value(tmp_path: pathlib.Path):
    '''
    Given: Registered widget value.
    When: Calling require_widget.
    Then: Returns stored value.
    '''
    widgets = interactive.NotebookWidgets()
    widgets.text('output_root', str(tmp_path / 'vol'))

    val = interactive.require_widget('output_root', widgets=widgets)
    assert val == str(tmp_path / 'vol')


def test_require_widget_runs_validator(tmp_path: pathlib.Path):
    '''
    Given: Widget value and custom validator.
    When: Calling require_widget.
    Then: Runs validator and returns transformed result.
    '''
    widgets = interactive.NotebookWidgets()
    widgets.text('output_root', str(tmp_path / 'valid'))

    def _validator(v):
        p = pathlib.Path(v)
        p.mkdir(parents=True, exist_ok=True)
        return p

    val = interactive.require_widget(
        'output_root',
        validator=_validator,
        widgets=widgets,
    )
    assert isinstance(val, pathlib.Path)
    assert val == tmp_path / 'valid'


def test_require_widget_validator_failure():
    '''
    Given: Widget value that fails validation.
    When: Calling require_widget.
    Then: Wraps failure in MissingRequiredInputError.
    '''
    widgets = interactive.NotebookWidgets()
    widgets.text('output_root', '/Workspace/Users/test')

    def _reject_workspace(v):
        if '/Workspace' in str(v):
            raise ValueError('Workspace disallowed')
        return True

    with pytest.raises(interactive.MissingRequiredInputError) as exc_info:
        interactive.require_widget(
            'output_root',
            validator=_reject_workspace,
            widgets=widgets,
        )

    assert 'Workspace disallowed' in str(exc_info.value)


# ----- `safe_training_session` tests
def test_safe_training_session_normal_exit():
    '''
    Given: An uninterrupted block wrapped in `safe_training_session`.
    When: Block executes to completion.
    Then: State records uninterrupted execution.
    '''
    with interactive.safe_training_session() as state:
        assert state['interrupted'] is False
        _ = 1 + 1

    assert state['interrupted'] is False


def test_safe_training_session_handles_keyboard_interrupt(capsys: pytest.CaptureFixture):
    '''
    Given: A simulated KeyboardInterrupt inside safe_training_session.
    When: Cell is interrupted.
    Then: State records interruption and halts cleanly without crash.
    '''
    with interactive.safe_training_session(reraise=False) as state:
        raise KeyboardInterrupt('Simulated notebook stop button click')

    assert state['interrupted'] is True
    captured = capsys.readouterr()
    assert '[INTERRUPTED]' in captured.out


def test_safe_training_session_reraises_when_requested():
    '''
    Given: safe_training_session with reraise=True.
    When: KeyboardInterrupt occurs.
    Then: Re-raises KeyboardInterrupt after cleanup.
    '''
    with pytest.raises(KeyboardInterrupt):
        with interactive.safe_training_session(reraise=True):
            raise KeyboardInterrupt('User stop')


# ----- Notebook structure audit tests
def test_02_model_train_notebook_structure():
    '''
    Given: 02_model_train.ipynb notebook file.
    When: Auditing cell definitions and structure.
    Then: Verify widgets are isolated, validation precedes training, and
        no hardcoded cloud paths exist.
    '''
    nb_path = pathlib.Path('notebooks/02_model_train.ipynb')
    assert nb_path.is_file()

    with open(nb_path, encoding='utf-8') as f:
        data = json.load(f)

    cell_sources = [''.join(c.get('source', [])) for c in data['cells']]

    # 1. Check for separate widget, validation, and training cells
    widget_cell = next(s for s in cell_sources if "widgets.text" in s and "'output_root'" in s)
    val_cell = next(s for s in cell_sources if "runtime.require_widget" in s and "'output_root'" in s)
    train_cell = next(s for s in cell_sources if "runtime.safe_training_session" in s)

    # 2. Check that output_root defaults to empty string
    assert "default=''" in widget_cell or 'default=""' in widget_cell

    # 3. Check that validation cell precedes training cell
    widget_idx = cell_sources.index(widget_cell)
    val_idx = cell_sources.index(val_cell)
    train_idx = cell_sources.index(train_cell)

    assert widget_idx < val_idx < train_idx

    # 4. Check no hardcoded workspace or volume paths in widget definitions
    assert '/Volumes/' not in widget_cell
    assert '/Workspace/' not in widget_cell

    # 5. Check explicit seed/deterministic configuration wiring
    assert "widgets.int('seed'" in widget_cell
    assert "widgets.boolean('deterministic'" in widget_cell
    assert any('configurator.set_seed(' in s for s in cell_sources)


def test_03_study_notebook_structures_and_configurator_smoke(
    tmp_path: pathlib.Path,
):
    '''
    Given: `03_study_baseline.ipynb` and `03_study_sweep.ipynb`.
    When: Auditing structure and running configurator setup headlessly.
    Then: Validate widget isolation, explicit seed fields, and valid
        `running_root_config` assembly across all configurator paths.
    '''
    nb_sweep = json.loads(
        pathlib.Path('notebooks/03_study_sweep.ipynb').read_text(
            encoding='utf-8'
        )
    )
    nb_sweep_src = '\n'.join(
        ''.join(c.get('source', [])) for c in nb_sweep['cells']
    )
    assert "widgets.int('seed'" in nb_sweep_src
    assert 'configurator.set_seed(' in nb_sweep_src

    nb_base = json.loads(
        pathlib.Path('notebooks/03_study_baseline.ipynb').read_text(
            encoding='utf-8'
        )
    )
    nb_base_sources = [''.join(c.get('source', [])) for c in nb_base['cells']]
    w_cell = next(
        s for s in nb_base_sources
        if 'widgets.text' in s and "'output_root'" in s
    )
    v_cell = next(
        s
        for s in nb_base_sources
        if 'runtime.require_widget' in s and "'output_root'" in s
    )
    r_cell = next(
        s for s in nb_base_sources if 'runtime.safe_training_session' in s
    )
    assert "default=''" in w_cell
    assert "widgets.boolean('allow_dirty', default=True" in w_cell
    assert '/Volumes/' not in w_cell
    assert '/Workspace/' not in w_cell
    assert (
        nb_base_sources.index(w_cell)
        < nb_base_sources.index(v_cell)
        < nb_base_sources.index(r_cell)
    )

    prep_dir = tmp_path / 'prepared_data'
    results_dir = tmp_path / 'results'
    catalog_dir = tmp_path / 'catalog'
    prep_dir.mkdir()
    results_dir.mkdir()
    catalog_dir.mkdir()

    train_cfg = (
        api.TrainingSessionConfigurator(
            upstream_dpath=prep_dir,
            output_dpath=results_dir,
        )
        .set_data_loading(batch_size=2, patch_size=16)
        .set_model(body='unet', bottleneck='conv', base_channel=4)
        .set_runtime(
            max_epochs=1,
            active_heads=None,
            patience_epoch=None,
            track_heads=None,
        )
        .set_seed(42, deterministic=True)
        .running_root_config
    )
    assert train_cfg.session.seed == 42
    assert train_cfg.session.deterministic is True

    sweep_cfg = (
        api.StudySweepConfigurator(
            upstream_dpath=prep_dir,
            output_dpath=results_dir,
            seed=77,
            deterministic=True,
        )
        .set_data_loading(batch_size=2, patch_size=16)
        .set_runtime(
            max_epochs=1,
            active_heads=None,
            patience_epoch=None,
            track_heads=None,
        )
        .set_sweep('smoke_sweep', 'base', n_trials=2)
        .set_seed(77, deterministic=True)
        .running_root_config
    )
    assert sweep_cfg.session.seed == 77
    assert sweep_cfg.study.sweep.seed == 77

    base_cfg = (
        api.StudyBaselineConfigurator(
            upstream_dpath=prep_dir,
            output_dpath=results_dir,
            catalog_dpath=catalog_dir,
            deterministic=True,
        )
        .set_baseline('smoke_v1', seeds=[42, 43, 44])
        .set_session_mode('continuous')
        .set_data_loading(batch_size=2, patch_size=16)
        .set_model(body='unet', bottleneck='conv', base_channel=4)
        .set_runtime(
            max_epochs=1,
            active_heads=None,
            patience_epoch=None,
            track_heads=None,
        )
        .running_root_config
    )
    assert base_cfg.study.baseline.seeds == [42, 43, 44]
    assert base_cfg.session.deterministic is True
