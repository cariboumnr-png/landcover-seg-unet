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

'''Boundary contract tests for `landseg.runtime` (ARCHITECTURE.md §4.3).'''

# standard imports
import logging
import pathlib
import pickle
import random
import subprocess
import tempfile
import types
# third-party imports
import numpy
import pytest
import torch
import torch.utils.data
# local imports
import landseg.runtime as runtime


# ----- seeding and determinism
def test_seed_everything_and_dataloader_determinism():
    '''
    Given: Deterministic seed values for Python, NumPy, and PyTorch.
    When: Calling `seed_everything`, `make_dataloader_generator`, and
        `make_worker_init_fn`.
    Then: Produce identical sequences for equal seeds and diverge otherwise.
    '''
    runtime.seed_everything(123)
    seq_a = (
        [random.random() for _ in range(3)],
        numpy.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )
    runtime.seed_everything(123)
    seq_b = (
        [random.random() for _ in range(3)],
        numpy.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )
    runtime.seed_everything(456)
    seq_c = (
        [random.random() for _ in range(3)],
        numpy.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )
    assert seq_a == seq_b
    assert seq_a != seq_c

    try:
        runtime.seed_everything(7, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled() is True
        runtime.seed_everything(7, deterministic=False)
        assert torch.are_deterministic_algorithms_enabled() is False
    finally:
        torch.use_deterministic_algorithms(False)

    ds = torch.utils.data.TensorDataset(torch.arange(12))
    order_a = [
        b[0].tolist()
        for b in torch.utils.data.DataLoader(
            ds,
            batch_size=3,
            shuffle=True,
            generator=runtime.make_dataloader_generator(99),
        )
    ]
    order_b = [
        b[0].tolist()
        for b in torch.utils.data.DataLoader(
            ds,
            batch_size=3,
            shuffle=True,
            generator=runtime.make_dataloader_generator(99),
        )
    ]
    order_c = [
        b[0].tolist()
        for b in torch.utils.data.DataLoader(
            ds,
            batch_size=3,
            shuffle=True,
            generator=runtime.make_dataloader_generator(100),
        )
    ]
    assert order_a == order_b
    assert order_a != order_c

    init_fn = runtime.make_worker_init_fn(2026)
    restored = pickle.loads(pickle.dumps(init_fn))
    restored(0)
    w0_a = (random.random(), float(numpy.random.rand()), float(torch.rand(())))
    restored(0)
    w0_b = (random.random(), float(numpy.random.rand()), float(torch.rand(())))
    restored(1)
    w1_a = (random.random(), float(numpy.random.rand()), float(torch.rand(())))
    assert w0_a == w0_b
    assert w0_a != w1_a


@pytest.mark.parametrize('bad_seed', [-1, True, False, '42', 1.5])
def test_seeding_rejects_invalid_seeds(bad_seed):
    '''
    Given: Invalid seed values (negative, boolean, non-int).
    When: Invoking `seed_everything` or DataLoader seed factories.
    Then: Raise `ValueError`.
    '''
    with pytest.raises(ValueError, match='non-negative integer'):
        runtime.seed_everything(bad_seed)
    with pytest.raises(ValueError, match='non-negative integer'):
        runtime.make_dataloader_generator(bad_seed)
    with pytest.raises(ValueError, match='non-negative integer'):
        runtime.make_worker_init_fn(bad_seed)


# ----- hardware and device resolution
def test_hardware_device_and_environment_info(monkeypatch: pytest.MonkeyPatch):
    '''
    Given: Explicit and auto compute targets with mocked CUDA boundary.
    When: Calling `resolve_device`, `get_device_name`, and
        `collect_environment_info`.
    Then: Resolve targets, device names, and environment metadata cleanly.
    '''
    assert runtime.resolve_device('cpu') == 'cpu'
    assert runtime.resolve_device(torch.device('cpu')) == 'cpu'
    assert runtime.get_device_name('cpu') == 'cpu'
    assert runtime.get_device_name('mps') == 'Apple Silicon (MPS)'
    assert runtime.resolve_amp_dtype('mps') is torch.float16
    assert isinstance(runtime.is_cpu_bf16_supported(), bool)

    expected_cpu_amp = (
        torch.bfloat16 if runtime.is_cpu_bf16_supported() else None
    )
    assert runtime.resolve_amp_dtype('cpu') is expected_cpu_amp

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    if hasattr(torch.backends, 'mps'):
        monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    assert runtime.resolve_device('auto') == 'cpu'
    with pytest.raises(ValueError, match='CUDA is not available'):
        runtime.resolve_device('cuda')

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        'get_device_name',
        lambda idx: 'NVIDIA RTX 4090',
    )
    monkeypatch.setattr(
        torch.cuda,
        'get_device_capability',
        lambda idx: (8, 9),
    )
    assert runtime.resolve_device('auto') == 'cuda'
    assert runtime.get_device_name('cuda:0') == 'NVIDIA RTX 4090'

    monkeypatch.setenv('DATABRICKS_RUNTIME_VERSION', '15.4')
    monkeypatch.setenv('DB_CLUSTER_ID', 'cluster-01')
    cpu_env = runtime.collect_environment_info('cpu', use_amp=False)
    assert cpu_env['device'] == 'cpu'
    assert cpu_env['amp_dtype'] == 'float32'
    assert cpu_env['databricks_runtime'] == '15.4'
    cuda_env = runtime.collect_environment_info('cuda:0', use_amp=True)
    assert cuda_env['device_name'] == 'NVIDIA RTX 4090'
    assert cuda_env['amp_dtype'] == 'float16'


@pytest.mark.parametrize(
    ('name', 'capability', 'expected'),
    [
        ('NVIDIA T600 Laptop GPU', (7, 5), None),
        ('NVIDIA GeForce GTX 1650', (7, 5), None),
        ('NVIDIA GeForce GTX 1080', (6, 1), None),
        ('NVIDIA GeForce RTX 2080', (7, 5), torch.float16),
        ('NVIDIA RTX 4090', (8, 9), torch.float16),
    ],
)
def test_resolve_amp_dtype_cuda_variants(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    capability: tuple[int, int],
    expected: torch.dtype | None,
):
    '''
    Given: CUDA GPUs across GTX, T-series, and RTX capabilities.
    When: Calling `resolve_amp_dtype`.
    Then: Enable `float16` only on Tensor-Core RTX architectures.
    '''
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda idx: name)
    monkeypatch.setattr(
        torch.cuda,
        'get_device_capability',
        lambda idx: capability,
    )
    assert runtime.resolve_amp_dtype('cuda:0') is expected


# ----- concurrency and parallel execution
def test_concurrency_workers_and_parallel_executor(
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: `LANDSEG_MAX_WORKERS` overrides and independent task callables.
    When: Resolving worker count and executing jobs via `ParallelExecutor`.
    Then: Honor valid env overrides, preserve order, and capture failures.
    '''
    assert runtime.CORE_N >= 1
    assert runtime.get_default_worker_count() >= 1
    monkeypatch.setenv('LANDSEG_MAX_WORKERS', '6')
    assert runtime.get_default_worker_count() == 6
    monkeypatch.setenv('LANDSEG_MAX_WORKERS', 'invalid')
    assert runtime.get_default_worker_count() >= 1

    executor = runtime.ParallelExecutor(
        max_workers=2,
        use_threads=True,
        show_progress=False,
    )
    results = executor.run([
        (_square, (2,), {}),
        (_failing_func, (3,), {}),
        (_square, (4,), {}),
    ])
    assert results[0] == 4
    assert isinstance(results[1], dict)
    assert 'Failed with input 3' in results[1]['error']
    assert 'ValueError' in results[1]['traceback']
    assert results[2] == 16


# ----- platform detection
def test_platform_probes_and_dbutils(monkeypatch: pytest.MonkeyPatch):
    '''
    Given: Environment variables and `dbutils` probe conditions.
    When: Querying Databricks, notebook, cluster, runtime, and git probes.
    Then: Return expected strings, booleans, or explicit sentinel objects.
    '''
    monkeypatch.delenv('DATABRICKS_RUNTIME_VERSION', raising=False)
    monkeypatch.delenv('DB_CLUSTER_ID', raising=False)
    assert not runtime.is_databricks()
    assert not runtime.is_notebook()
    assert runtime.get_cluster_id() == 'local-environment'
    assert runtime.get_runtime_version() == 'local'

    monkeypatch.setenv('DATABRICKS_RUNTIME_VERSION', '15.4')
    monkeypatch.setenv('DB_CLUSTER_ID', 'cluster-gpu-test')
    assert runtime.is_databricks()
    assert runtime.get_cluster_id() == 'cluster-gpu-test'
    assert runtime.get_runtime_version() == '15.4'

    monkeypatch.setenv('GIT_COMMIT', 'abc123def456')
    assert runtime.get_git_commit() == 'abc123def456'
    monkeypatch.delenv('GIT_COMMIT', raising=False)
    monkeypatch.setenv('DATABRICKS_GIT_COMMIT', 'db_commit_999')
    assert runtime.get_git_commit() == 'db_commit_999'

    sentinel = object()
    assert runtime.get_dbutils(sentinel) is sentinel
    assert runtime.get_dbutils() is None


@pytest.mark.parametrize(
    ('returncode', 'stdout', 'expected'),
    [
        (0, '', False),
        (0, ' M notebooks/03_study_baseline.ipynb\n', False),
        (0, ' M notebooks/03_study_baseline.ipynb\n M src/file.py\n', True),
        (0, ' M src/file.py\n', True),
        (128, '', None),
    ],
)
def test_is_git_dirty_subprocess_boundary(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    expected: bool | None,
):
    '''
    Given: Mocked `subprocess.run` output for `git status --porcelain`.
    When: Calling `is_git_dirty`.
    Then: Ignore notebook edits and handle errors gracefully.
    '''
    monkeypatch.setattr(
        subprocess,
        'run',
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=['git', 'status', '--porcelain'],
            returncode=returncode,
            stdout=stdout,
        ),
    )
    assert runtime.is_git_dirty() is expected

    def _raise_oserror(*_args, **_kwargs):
        raise OSError('git not found')

    monkeypatch.setattr(subprocess, 'run', _raise_oserror)
    assert runtime.is_git_dirty() is None


# ----- interactive widgets and safe session
def test_notebook_widgets_and_require_widget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    '''
    Given: `NotebookWidgets` with env overrides and fake `dbutils`.
    When: Declaring widgets and validating required inputs.
    Then: Parse typed values, enforce validators, and raise on missing.
    '''
    monkeypatch.delenv('LANDSEG_BATCH_SIZE', raising=False)
    monkeypatch.setenv('LANDSEG_DEVICE', 'cuda:1')
    widgets = runtime.NotebookWidgets()
    assert not widgets.has_dbutils
    assert widgets.text('exp_name', 'run_01') == 'run_01'
    assert widgets.int('batch_size', 16) == 16
    assert widgets.float('lr', 1e-4) == 0.0001
    assert widgets.boolean('use_amp', True) is True
    assert widgets.dropdown('device', 'cpu', ['cpu', 'cuda:1']) == 'cuda:1'
    assert widgets.multiselect('bands', 'blue, red', ['blue', 'red']) == [
        'blue',
        'red',
    ]
    assert widgets.path('out_dir', tmp_path / 'out') == tmp_path / 'out'
    assert widgets.to_dict()['batch_size'] == 16

    fake_db = types.SimpleNamespace(
        widgets=_FakeWidgets({'batch_size': '32', 'is_eval': 'false'})
    )
    db_widgets = runtime.NotebookWidgets(dbutils=fake_db)
    assert db_widgets.has_dbutils
    assert db_widgets.int('batch_size', default=16) == 32
    assert db_widgets.boolean('is_eval', default=True) is False
    db_widgets.remove('batch_size')
    assert fake_db.widgets.get_val('batch_size') is None

    monkeypatch.delenv('LANDSEG_OUTPUT_ROOT', raising=False)
    monkeypatch.delenv('OUTPUT_ROOT', raising=False)
    widgets.remove_all()
    with pytest.raises(runtime.MissingRequiredInputError, match='output_root'):
        runtime.require_widget('output_root', widgets=widgets)

    widgets.text('output_root', str(tmp_path / 'vol'))
    resolved = runtime.require_widget(
        'output_root',
        validator=pathlib.Path,
        widgets=widgets,
    )
    assert resolved == tmp_path / 'vol'

    with pytest.raises(runtime.MissingRequiredInputError, match='disallowed'):
        runtime.require_widget(
            'output_root',
            validator=lambda _v: (_ for _ in ()).throw(ValueError('disallowed')),
            widgets=widgets,
        )


def test_safe_training_session_interrupt_handling(capsys):
    '''
    Given: `safe_training_session` context manager.
    When: Completing normally or catching `KeyboardInterrupt`.
    Then: Track interruption state and respect `reraise` flag.
    '''
    with runtime.safe_training_session() as state:
        assert state['interrupted'] is False
    assert state['interrupted'] is False

    with runtime.safe_training_session(reraise=False) as state:
        raise KeyboardInterrupt('stop')
    assert state['interrupted'] is True
    assert '[INTERRUPTED]' in capsys.readouterr().out

    with pytest.raises(KeyboardInterrupt):
        with runtime.safe_training_session(reraise=True):
            raise KeyboardInterrupt('stop')


# ----- structured logging
def test_logger_lifecycle_and_levels(tmp_path: pathlib.Path):
    '''
    Given: `Logger` with console disabled or file logging enabled.
    When: Writing messages at multiple levels, `skip_log`, and separators.
    Then: Persist eligible messages, omit skipped ones, and avoid dupes.
    '''
    silent_fp = tmp_path / 'silent.log'
    silent = runtime.Logger(
        name='test_silent_logger',
        log_file=silent_fp,
        console_lvl=None,
    )
    stream_handlers = [
        h
        for h in silent.logger.handlers
        if isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
    ]
    assert not stream_handlers
    silent.close()

    log_fp = tmp_path / 'levels.log'
    log_inst = runtime.Logger(
        name='test_levels_boundary',
        log_file=log_fp,
        log_lvl=logging.INFO,
        enable_file_log=True,
    )
    log_inst.info('persisted info')
    log_inst.debug('filtered debug')
    log_inst.warning('persisted warn')
    log_inst.info('skipped info', skip_log=True)
    try:
        raise ValueError('boom')
    except ValueError:
        log_inst.exception('caught boom')
    log_inst.log_sep(sep='*', ln=8)
    log_inst.close()

    content = log_fp.read_text(encoding='utf-8')
    assert 'persisted info' in content
    assert 'filtered debug' not in content
    assert 'persisted warn' in content
    assert 'skipped info' not in content
    assert 'ValueError: boom' in content
    assert '********' in content


def test_logger_default_path_avoids_cwd_pollution(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    '''
    Given: A clean working directory and no explicit `log_file`.
    When: Constructing console-only and default file `Logger` instances.
    Then: Route defaults to system tempdir and do not create `logs/`.
    '''
    monkeypatch.chdir(tmp_path)
    expected_fp = pathlib.Path(tempfile.gettempdir()) / 'proj.log'

    console_only = runtime.Logger(
        name='test_no_file_log_cwd',
        console_lvl=None,
        enable_file_log=False,
    )
    assert console_only.log_file == expected_fp
    assert not (tmp_path / 'logs').exists()
    console_only.close()

    default_file = runtime.Logger(
        name='test_default_file_log_cwd',
        console_lvl=None,
        enable_file_log=True,
    )
    assert default_file.log_file == expected_fp
    assert not (tmp_path / 'logs').exists()
    default_file.close()


# ----- primitive validators
_VAL = runtime.validator


@pytest.mark.parametrize(
    ('fn', 'args', 'expected'),
    [
        (_VAL.require_types, (10, int), 10),
        (_VAL.require_numeric, (1.5, float), 1.5),
        (_VAL.require_finite, (-2.5,), -2.5),
        (_VAL.require_numeric_min, (5, 3, int), 5),
        (_VAL.require_numeric_max, (3, 5, int), 3),
        (_VAL.require_numeric_range, (5, (0, 10), int), 5),
        (_VAL.require_string, ('EPSG:2958',), 'EPSG:2958'),
        (_VAL.require_value_from, ('rgb', ('rgb', 'all'), str), 'rgb'),
        (
            _VAL.require_mapping,
            (types.MappingProxyType({'a': 1}),),
            {'a': 1},
        ),
        (_VAL.require_mapping_str_v, ({'a': 'x'},), {'a': 'x'}),
        (_VAL.require_sequence, ([1, 2],), (1, 2)),
        (_VAL.require_numeric_sequence, ([1, 2], int, 2), (1, 2)),
        (
            _VAL.require_string_sequence,
            (['rgb', 'nir'], 2),
            ('rgb', 'nir'),
        ),
    ],
)
def test_validator_accepts_valid_inputs(fn, args, expected):
    '''
    Given: Valid primitive inputs to `runtime.validator` helpers.
    When: Calling each validator function.
    Then: Return normalized valid outputs.
    '''
    assert fn(*args) == expected


@pytest.mark.parametrize(
    ('fn', 'args', 'exc_type'),
    [
        (_VAL.require_types, ('x', int), _VAL.ValidationError),
        (_VAL.require_numeric, (True, None), _VAL.ValidationError),
        (_VAL.require_finite, (float('nan'),), _VAL.ValidationError),
        (_VAL.require_numeric_min, (2, 3, int), _VAL.ValidationError),
        (_VAL.require_numeric_max, (4, 3, int), _VAL.ValidationError),
        (
            _VAL.require_numeric_range,
            (11, (0, 10), int),
            _VAL.ValidationError,
        ),
        (_VAL.require_string, ('',), ValueError),
        (_VAL.require_string, (123,), TypeError),
        (
            _VAL.require_value_from,
            ('dem', ('rgb', 'all'), str),
            _VAL.ValidationError,
        ),
        (_VAL.require_value_from, ('a', 'abc', str), _VAL.ValidationError),
        (_VAL.require_mapping, ({},), ValueError),
        (_VAL.require_mapping_str_v, ({'a': ''},), ValueError),
        (_VAL.require_sequence, ('abc',), _VAL.ValidationError),
        (
            _VAL.require_numeric_sequence,
            ([1, '2'], None, None),
            _VAL.ValidationError,
        ),
        (_VAL.require_string_sequence, (['rgb', 1], None), TypeError),
    ],
)
def test_validator_rejects_invalid_inputs(fn, args, exc_type):
    '''
    Given: Invalid primitive inputs to `runtime.validator` helpers.
    When: Calling each validator function.
    Then: Raise the expected validation error.
    '''
    with pytest.raises(exc_type):
        fn(*args)


def test_validator_require_file(tmp_path: pathlib.Path):
    '''
    Given: Existing, missing, directory, and optional file paths.
    When: Calling `runtime.validator.require_file`.
    Then: Return `Path` for valid files and raise on missing or dirs.
    '''
    src = tmp_path / 'input.tif'
    src.write_bytes(b'test')
    assert runtime.validator.require_file(str(src)) == src
    assert runtime.validator.require_file(src) == src
    assert runtime.validator.require_file(None, missing_ok=True) is None

    with pytest.raises(runtime.validator.ValidationError):
        runtime.validator.require_file(None)
    with pytest.raises(runtime.validator.ValidationError):
        runtime.validator.require_file(tmp_path / 'missing.tif')
    with pytest.raises(runtime.validator.ValidationError):
        runtime.validator.require_file(tmp_path)


# ----- private helpers
def _square(x: int) -> int:
    '''Return the square of an integer.'''
    return x * x


def _failing_func(x: int) -> int:
    '''Raise a `ValueError` for testing error capture.'''
    raise ValueError(f'Failed with input {x}')


class _FakeWidgets:
    '''Minimal fake Databricks widgets stub for testing.'''

    def __init__(self, store: dict[str, str] | None = None):
        self._store = dict(store) if store else {}

    def text(self, name: str, default: str, label: str = '') -> None:
        '''Register a default text widget if unset.'''
        _ = label
        self._store.setdefault(name, str(default))

    def dropdown(
        self,
        name: str,
        default: str,
        choices: list[str],
        label: str = '',
    ) -> None:
        '''Register a default dropdown widget if unset.'''
        _ = choices, label
        self._store.setdefault(name, str(default))

    def get(self, name: str) -> str:
        '''Return stored widget value by name.'''
        return self._store[name]

    def get_val(self, name: str) -> str | None:
        '''Return stored widget value or `None`.'''
        return self._store.get(name)

    def remove(self, name: str) -> None:
        '''Remove widget entry if present.'''
        self._store.pop(name, None)
