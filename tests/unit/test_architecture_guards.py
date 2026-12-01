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

'''Architectural tier, boundary wall, lazy import, and convention guards.'''

# standard imports
import ast
import importlib
import pathlib
import pkgutil
import types
# third-party imports
import pytest
# local imports
import landseg

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / 'src' / 'landseg'
_TESTS_ROOT = _REPO_ROOT / 'tests'
_NOTEBOOKS_ROOT = _REPO_ROOT / 'notebooks'

_CROWN_MARKER = 'Copyright © His Majesty the King in right of Ontario'

_ALLOWED_CROSS_PKG_DEPS: dict[str, set[str]] = {
    'core': set(),
    'runtime': set(),
    'configs': {'runtime'},
    'artifacts': {'core', 'configs', 'runtime'},
    'knowledge': {'core', 'configs', 'runtime', 'artifacts'},
    'visual': {'core', 'runtime'},
    'geopipe': {'core', 'configs', 'runtime', 'artifacts', 'knowledge'},
    'models': {'core', 'configs', 'runtime'},
    'session': {'core', 'configs', 'runtime', 'artifacts', 'visual'},
    'study': {'core', 'configs', 'runtime', 'artifacts', 'session'},
    'mlops': {
        'core',
        'configs',
        'runtime',
        'artifacts',
        'geopipe',
        'models',
        'session',
        'study',
    },
    'execution': {
        'core',
        'configs',
        'runtime',
        'artifacts',
        'knowledge',
        'visual',
        'geopipe',
        'models',
        'session',
        'study',
        'mlops',
    },
    'adapters': {'core', 'configs', 'runtime', 'artifacts', 'execution'},
    'testing': {'core', 'configs', 'runtime', 'artifacts'},
}

_WALL_FORBIDDEN: dict[str, set[str]] = {
    'core': {
        'hydra',
        'matplotlib',
        'mlflow',
        'omegaconf',
        'optuna',
        'rasterio',
        'yaml',
    },
    'configs': {
        'hydra',
        'matplotlib',
        'mlflow',
        'omegaconf',
        'optuna',
        'rasterio',
        'torch',
    },
    'models': {
        'hydra',
        'matplotlib',
        'mlflow',
        'omegaconf',
        'optuna',
        'pandas',
        'rasterio',
    },
    'adapters': {'mlflow', 'optuna', 'rasterio', 'torch'},
}

_ALLOWED_TEST_FACADES = frozenset({
    'landseg.adapters.api',
    'landseg.adapters.cli',
})
_SUBSYSTEM_SUITES = frozenset({'geopipe', 'models', 'session'})


# ----- private discovery helpers
def _discover_lazy_modules() -> list[types.ModuleType]:
    '''Discover package modules in `landseg` defining `__getattr__`.'''
    modules = [landseg] if '__getattr__' in landseg.__dict__ else []
    prefix = landseg.__name__ + '.'
    for _, modname, ispkg in pkgutil.walk_packages(landseg.__path__, prefix):
        if ispkg:
            try:
                mod = importlib.import_module(modname)
                if '__getattr__' in mod.__dict__ and hasattr(mod, '__all__'):
                    modules.append(mod)
            except Exception:  # pylint: disable=broad-exception-caught
                pass
    return modules


_LAZY_MODULES = _discover_lazy_modules()


# ----- tier dependency and isolation guards
def test_src_tier_dependency_dag():
    '''
    Given: All Python modules under `src/landseg/`.
    When: Inspecting AST imports across first-class packages.
    Then: Enforce downward-only tiers, peer isolation, and no `testing` deps.
    '''
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        rel = py_fpath.relative_to(_SRC_ROOT)
        if len(rel.parts) < 2:
            continue
        pkg = rel.parts[0]
        allowed = _ALLOWED_CROSS_PKG_DEPS.get(pkg, set())
        tree = _parse_file(py_fpath)
        for mod in _iter_landseg_imports(tree):
            target = mod.split('.')[1]
            if target != pkg and not target.startswith('_'):
                if target not in allowed:
                    violations.append(f'{rel}: {mod}')
    assert not violations


def test_src_cross_package_imports_target_public_surfaces():
    '''
    Given: All Python modules under `src/landseg/`.
    When: Inspecting cross-package `landseg.*` imports via AST.
    Then: Every cross-package import targets a 2-segment `landseg.<pkg>`.
    '''
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        rel = py_fpath.relative_to(_SRC_ROOT)
        if len(rel.parts) < 2:
            continue
        pkg = rel.parts[0]
        tree = _parse_file(py_fpath)
        for mod in _iter_landseg_imports(tree):
            parts = mod.split('.')
            target = parts[1]
            if target != pkg and not target.startswith('_') and len(parts) >= 3:
                violations.append(f'{rel}: {mod}')
    assert not violations


# ----- boundary wall purity guards
def test_package_boundary_walls():
    '''
    Given: Pure boundary packages (`core`, `configs`, `models`, `adapters`).
    When: Inspecting top-level runtime imports outside `TYPE_CHECKING`.
    Then: Forbidden heavyweight or cross-layer libraries are absent.
    '''
    violations: list[str] = []
    for pkg, forbidden in _WALL_FORBIDDEN.items():
        for py_fpath in sorted((_SRC_ROOT / pkg).rglob('*.py')):
            tree = _parse_file(py_fpath)
            for node in tree.body:
                for mod in _node_import_names(node):
                    top = mod.split('.')[0]
                    if top in forbidden:
                        rel = py_fpath.relative_to(_SRC_ROOT)
                        violations.append(f'{rel}: {mod}')
    assert not violations


# ----- artifact path ownership and notebook guards
def test_no_glob_in_visual_mlops_or_model_train_notebook():
    '''
    Given: `visual`, `mlops`, and training/study notebooks.
    When: Scanning source text for `glob(`.
    Then: Zero ad-hoc globbing remains in any of those targets.
    '''
    targets = [
        *sorted((_SRC_ROOT / 'visual').rglob('*.py')),
        *sorted((_SRC_ROOT / 'mlops').rglob('*.py')),
        _NOTEBOOKS_ROOT / '02_model_train.ipynb',
        _NOTEBOOKS_ROOT / '03_study_baseline.ipynb',
        _NOTEBOOKS_ROOT / '03_study_sweep.ipynb',
    ]
    hits = [
        str(p)
        for p in targets
        if 'glob(' in p.read_text(encoding='utf-8')
    ]
    assert hits == []


def test_checkpoint_globs_confined_to_artifacts_and_session():
    '''
    Given: All source files under `src/landseg/`.
    When: Scanning for literal `'*_best.pt'` or `'**/*.pt'` patterns.
    Then: Occurrences are confined to `artifacts` and `session`.
    '''
    allowed_roots = {
        _SRC_ROOT / 'artifacts',
        _SRC_ROOT / 'session',
    }
    patterns = ('*_best.pt', '**/*.pt')
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        if any(py_fpath.is_relative_to(root) for root in allowed_roots):
            continue
        content = py_fpath.read_text(encoding='utf-8')
        for pat in patterns:
            if pat in content:
                violations.append(f'{py_fpath}: {pat}')
    assert not violations


def test_run_record_filename_confined_to_artifacts():
    '''
    Given: All source files under `src/landseg/`.
    When: Scanning for literal `'run_record.json'` filename strings.
    Then: Occurrences are confined to `src/landseg/artifacts/`.
    '''
    allowed_root = _SRC_ROOT / 'artifacts'
    violations = [
        str(py_fpath)
        for py_fpath in sorted(_SRC_ROOT.rglob('*.py'))
        if not py_fpath.is_relative_to(allowed_root)
        and 'run_record.json' in py_fpath.read_text(encoding='utf-8')
    ]
    assert not violations


def test_catalog_filenames_confined_to_artifacts():
    '''
    Given: All source files under `src/landseg/`.
    When: Inspecting AST string constants for `'index.json'` and `'entries'`.
    Then: Catalog path string literals appear only inside `artifacts`.
    '''
    _assert_string_constants_confined_to_artifacts({'index.json', 'entries'})


def test_sweep_filenames_confined_to_artifacts():
    '''
    Given: All source files under `src/landseg/`.
    When: Inspecting AST constants for `'sweep_summary.json'` and `'trials.csv'`.
    Then: Sweep artifact filenames appear only inside `artifacts`.
    '''
    _assert_string_constants_confined_to_artifacts(
        {'sweep_summary.json', 'trials.csv'}
    )


def test_study_baseline_notebook_import_boundaries_and_structure():
    '''
    Given: `notebooks/03_study_baseline.ipynb` JSON document.
    When: Parsing code cells via AST for `landseg` imports.
    Then: Restrict `landseg` imports to allowed top-level facades.
    '''
    _assert_notebook_landseg_imports(
        _NOTEBOOKS_ROOT / '03_study_baseline.ipynb'
    )


def test_study_sweep_notebook_import_boundaries_and_structure():
    '''
    Given: `notebooks/03_study_sweep.ipynb` JSON document.
    When: Parsing code cells via AST for `landseg` imports.
    Then: Restrict `landseg` imports to allowed top-level facades.
    '''
    _assert_notebook_landseg_imports(_NOTEBOOKS_ROOT / '03_study_sweep.ipynb')


# ----- lazy package export guards
@pytest.mark.parametrize('module', _LAZY_MODULES, ids=lambda m: m.__name__)
def test_package_lazy_imports(module: types.ModuleType):
    '''
    Given: Package module in `landseg` implementing lazy `__getattr__`.
    When: Accessing every symbol declared in `__all__`.
    Then: Resolve attributes and raise `AttributeError` on invalid.
    '''
    assert hasattr(module, '__all__'), f'{module.__name__} missing __all__'
    for symbol in module.__all__:
        attr = getattr(module, symbol, None)
        assert attr is not None, (
            f'Failed to resolve symbol {symbol!r} in {module.__name__}'
        )
    with pytest.raises(AttributeError, match='has no attribute'):
        _ = getattr(module, '_non_existent_invalid_symbol_')


def test_package_all_lists_are_ascii_sorted():
    '''
    Given: All `__init__.py` modules under `src/landseg/`.
    When: Inspecting literal `__all__` list assignments via AST.
    Then: Every `__all__` list matches flat ASCII `sorted()` order.
    '''
    violations: list[str] = []
    for init_fpath in sorted(_SRC_ROOT.rglob('__init__.py')):
        tree = _parse_file(init_fpath)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == '__all__':
                    symbols = ast.literal_eval(node.value)
                    if list(symbols) != sorted(symbols):
                        rel = init_fpath.relative_to(_SRC_ROOT)
                        violations.append(str(rel))
    assert not violations


# ----- repository convention guards
def test_crown_copyright_header_present():
    '''
    Given: All Python files in `src/landseg/` and `tests/`.
    When: Reading the first 20 lines of each file.
    Then: Every file carries the Ontario Crown Copyright header block.
    '''
    violations: list[str] = []
    for py_fpath in _iter_repo_python_files():
        lines = py_fpath.read_text(encoding='utf-8').splitlines()
        if len(lines) < 20 or _CROWN_MARKER not in lines[1]:
            violations.append(str(py_fpath.relative_to(_REPO_ROOT)))
    assert not violations


def test_no_abbreviated_numpy_or_pandas_aliases():
    '''
    Given: All Python files in `src/landseg/` and `tests/`.
    When: Inspecting AST `import` statements.
    Then: Zero files alias `numpy as np` or `pandas as pd`.
    '''
    violations: list[str] = []
    for py_fpath in _iter_repo_python_files():
        tree = _parse_file(py_fpath)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Import):
                continue
            for alias in node.names:
                if (alias.name, alias.asname) in {
                    ('numpy', 'np'),
                    ('pandas', 'pd'),
                }:
                    rel = py_fpath.relative_to(_REPO_ROOT)
                    violations.append(f'{rel}: {alias.name} as {alias.asname}')
    assert not violations


def test_no_script_local_pytest_fixtures():
    '''
    Given: All `test_*.py` files under `tests/`.
    When: Inspecting function decorators via AST.
    Then: Zero `@pytest.fixture` definitions appear outside `conftest.py`.
    '''
    violations: list[str] = []
    for py_fpath in sorted(_TESTS_ROOT.rglob('test_*.py')):
        tree = _parse_file(py_fpath)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if 'fixture' in ast.unparse(dec):
                        rel = py_fpath.relative_to(_REPO_ROOT)
                        violations.append(f'{rel}:{node.name}')
    assert not violations


def test_all_tests_have_given_when_then_docstrings():
    '''
    Given: All `test_*` functions under `tests/`.
    When: Inspecting function docstrings via AST.
    Then: Every test function documents its `Given` behavior contract.
    '''
    violations: list[str] = []
    for py_fpath in sorted(_TESTS_ROOT.rglob('test_*.py')):
        tree = _parse_file(py_fpath)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith('test_'):
                    doc = (ast.get_docstring(node) or '').lower()
                    if 'given' not in doc:
                        rel = py_fpath.relative_to(_REPO_ROOT)
                        violations.append(f'{rel}:{node.name}')
    assert not violations


# ----- test boundary surface guard
def test_all_test_suites_enforce_boundary_surfaces_and_no_protected_access():
    '''
    Given: All test suites and fixture files under `tests/`.
    When: Inspecting directory layout, `landseg.*` imports, and pylint
        pragmas across unit and integration suites.
    Then: Enforce zero `protected-access`, top-level facade imports on
        top-level unit/integration suites, own-package `__init__.py`
        facades on subsystem suites, and exact unit subdir layout.
    '''
    violations: list[str] = []
    unit_root = _TESTS_ROOT / 'unit'
    actual_subdirs = {
        p.name
        for p in unit_root.iterdir()
        if p.is_dir() and p.name != '__pycache__'
    }
    if actual_subdirs != _SUBSYSTEM_SUITES:
        violations.append(
            f'tests/unit subdirs {sorted(actual_subdirs)} '
            f'!= {sorted(_SUBSYSTEM_SUITES)}'
        )

    for py_fpath in sorted(_TESTS_ROOT.rglob('*.py')):
        if py_fpath.name == 'test_architecture_guards.py':
            continue
        rel = py_fpath.relative_to(_REPO_ROOT)
        text = py_fpath.read_text(encoding='utf-8')
        if 'protected-access' in text:
            violations.append(f'{rel}: protected-access pragma')
        rel_parts = py_fpath.relative_to(_TESTS_ROOT).parts
        is_suite = (
            rel_parts[0] == 'integration'
            or (rel_parts[0] == 'unit' and py_fpath.name != '__init__.py')
        )
        if not is_suite:
            continue
        own_pkg = _suite_own_package(rel_parts)
        tree = ast.parse(text)
        for mod in _iter_landseg_imports(tree):
            _check_test_import(rel, mod, own_pkg, violations)
    assert not violations


def _suite_own_package(rel_parts: tuple[str, ...]) -> str | None:
    '''Return owning `landseg` package for subsystem unit test paths.'''
    if (
        len(rel_parts) >= 3
        and rel_parts[0] == 'unit'
        and rel_parts[1] in _SUBSYSTEM_SUITES
    ):
        return rel_parts[1]
    return None


def _check_test_import(
    rel: pathlib.Path,
    mod: str,
    own_pkg: str | None,
    violations: list[str],
) -> None:
    '''Validate a single `landseg.*` import against test boundary rules.'''
    parts = mod.split('.')
    if len(parts) < 3 or mod in _ALLOWED_TEST_FACADES:
        return
    if own_pkg is not None and parts[1] == own_pkg:
        pkg_init = _SRC_ROOT.joinpath(*parts[1:]) / '__init__.py'
        if pkg_init.is_file():
            return
    violations.append(f'{rel}: deep import {mod}')


# ----- private helpers
def _parse_file(py_fpath: pathlib.Path) -> ast.Module:
    '''Parse a UTF-8 Python source file into an AST module.'''
    return ast.parse(py_fpath.read_text(encoding='utf-8'))


def _iter_repo_python_files() -> list[pathlib.Path]:
    '''Return all Python files under `src/landseg/` and `tests/`.'''
    return [*sorted(_SRC_ROOT.rglob('*.py')), *sorted(_TESTS_ROOT.rglob('*.py'))]


def _node_import_names(node: ast.AST) -> list[str]:
    '''Extract module names imported by a single AST import node.'''
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
        return [node.module]
    return []


def _iter_landseg_imports(tree: ast.Module) -> list[str]:
    '''Return all `landseg.*` module names imported anywhere in an AST.'''
    found: list[str] = []
    for node in ast.walk(tree):
        for mod in _node_import_names(node):
            if mod.startswith('landseg.'):
                found.append(mod)
    return found


def _assert_string_constants_confined_to_artifacts(
    restricted: set[str],
) -> None:
    '''Assert restricted string constants appear only under `artifacts`.'''
    allowed_root = _SRC_ROOT / 'artifacts'
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        if py_fpath.is_relative_to(allowed_root):
            continue
        tree = _parse_file(py_fpath)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in restricted
            ):
                violations.append(f'{py_fpath}: {node.value!r}')
    assert not violations


def _assert_notebook_landseg_imports(nb_fpath: pathlib.Path) -> None:
    '''Assert notebook code cells parse and import only top facades.'''
    import json  # pylint: disable=import-outside-toplevel

    assert nb_fpath.is_file()
    nb = json.loads(nb_fpath.read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4
    assert nb['cells']

    allowed_landseg = {
        'landseg.adapters.api',
        'landseg.artifacts',
        'landseg.mlops',
        'landseg.runtime',
        'landseg.study',
    }
    imported_landseg: list[str] = []
    for cell in nb['cells']:
        if cell.get('cell_type') != 'code':
            continue
        tree = ast.parse(''.join(cell.get('source', [])))
        for node in ast.walk(tree):
            for mod in _node_import_names(node):
                if mod.startswith('landseg'):
                    imported_landseg.append(mod)

    assert imported_landseg
    disallowed = [m for m in imported_landseg if m not in allowed_landseg]
    assert not disallowed
