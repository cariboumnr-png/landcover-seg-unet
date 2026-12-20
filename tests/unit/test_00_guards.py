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
import functools
import importlib
import json
import pathlib
import pkgutil
import types
import typing
# third-party imports
import pytest
# local imports
import landseg

_SELF_PATH = pathlib.Path(__file__).resolve()
_REPO_ROOT = _SELF_PATH.parents[2]
_SRC_ROOT = _REPO_ROOT / 'src' / 'landseg'
_TESTS_ROOT = _REPO_ROOT / 'tests'
_SCRIPTS_ROOT = _REPO_ROOT / 'scripts'
_NOTEBOOKS_ROOT = _REPO_ROOT / 'notebooks'


# ----- private types
class _SubstringRule(typing.NamedTuple):
    '''Substring confinement policy entry.'''
    allowed_pkgs: tuple[str, ...]
    patterns: tuple[str, ...]


# ----- policy constants
# tier dependency DAG
_CORE_RUNTIME = frozenset({'core', 'runtime'})
_BASE_DEPS = _CORE_RUNTIME | {'configs', 'artifacts'}
_ALLOWED_CROSS_PKG_DEPS: dict[str, frozenset[str]] = {
    # tier 0: foundation
    'core': frozenset(),
    'runtime': frozenset(),
    # tier 1: configs & storage
    'configs': frozenset({'runtime'}),
    'artifacts': _CORE_RUNTIME | {'configs'},
    # tier 2: domain subsystems
    'knowledge': _BASE_DEPS,
    'visual': _CORE_RUNTIME,
    'geopipe': _BASE_DEPS | {'knowledge'},
    'inference': _CORE_RUNTIME,
    'models': _CORE_RUNTIME | {'configs'},
    'session': _BASE_DEPS | {'visual'},
    'study': _BASE_DEPS | {'session'},
    # tier 3: orchestration, adapters & testing
    'mlops': _BASE_DEPS | {'geopipe', 'models', 'session', 'study'},
    'execution': _BASE_DEPS | {
        'knowledge',
        'visual',
        'geopipe',
        'inference',
        'models',
        'session',
        'study',
        'mlops',
    },
    'adapters': _BASE_DEPS | {'execution'},
    'testing': _BASE_DEPS,
}

# package boundary walls
_ORCHESTRATION_LIBS = frozenset({'hydra', 'mlflow', 'omegaconf', 'optuna'})
_WALL_FORBIDDEN: dict[str, frozenset[str]] = {
    'core': _ORCHESTRATION_LIBS | {'matplotlib', 'rasterio', 'yaml'},
    'configs': _ORCHESTRATION_LIBS | {'matplotlib', 'rasterio', 'torch'},
    'inference': _ORCHESTRATION_LIBS | {'matplotlib', 'pandas', 'rasterio'},
    'models': _ORCHESTRATION_LIBS | {'matplotlib', 'pandas', 'rasterio'},
    'adapters': frozenset({'mlflow', 'optuna', 'rasterio', 'torch'}),
    'adapters/api': frozenset({'hydra', 'omegaconf'}),
    'visual': _ORCHESTRATION_LIBS | {'rasterio'},
    'study': frozenset({'hydra', 'matplotlib', 'mlflow', 'rasterio'}),
    'testing': _ORCHESTRATION_LIBS | {'matplotlib', 'torch'},
}

# artifact ownership and notebook boundaries
_NO_GLOB_PACKAGES = ('visual', 'mlops')
_STUDY_NOTEBOOKS = ('03_study_baseline.ipynb', '03_study_sweep.ipynb')
_ALL_NOTEBOOKS = tuple(p.name for p in sorted(_NOTEBOOKS_ROOT.glob('*.ipynb')))
_ALLOWED_NOTEBOOK_IMPORTS = frozenset({
    'landseg.adapters.api',
    'landseg.artifacts',
    'landseg.mlops',
    'landseg.runtime',
    'landseg.study',
})
_CONFINED_SUBSTRINGS = {
    'checkpoint_globs': _SubstringRule(
        allowed_pkgs=('artifacts', 'session'),
        patterns=('*_best.pt', '**/*.pt'),
    ),
    'run_record_filename': _SubstringRule(
        allowed_pkgs=('artifacts',),
        patterns=('run_record.json',),
    ),
    'prediction_record_filename': _SubstringRule(
        allowed_pkgs=('artifacts',),
        patterns=('prediction_record.json',),
    ),
}
_CONFINED_LITERALS = {
    'catalog': frozenset({'index.json', 'entries'}),
    'sweep': frozenset({'sweep_summary.json', 'trials.csv'}),
}

# repository conventions and test boundaries
_CROWN_MARKER = 'Copyright © His Majesty the King in right of Ontario'
_FORBIDDEN_ALIASES = frozenset({('numpy', 'np'), ('pandas', 'pd')})
_ALLOWED_TEST_FACADES = frozenset({
    'landseg.adapters.api',
    'landseg.adapters.cli',
})
_UNIT_SUBDIRS = frozenset({'execution', 'geopipe', 'models', 'session'})
_SUBSYSTEM_SUITES = frozenset({'geopipe', 'models', 'session'})
_MAX_TEST_FILE_LINES = 1000
_MISSING = object()


# ----- tier dependency and isolation guards
def test_src_tier_dependency_dag():
    '''
    Given: All Python modules under `src/landseg/`.
    When: Inspecting AST imports across first-class packages.
    Then: Enforce downward-only tiers, peer isolation, and no `testing`.
    '''
    violations = [
        f'{rel}: {mod}'
        for rel, pkg, mod, parts in _iter_src_cross_pkg_imports()
        if parts[1] not in _ALLOWED_CROSS_PKG_DEPS.get(pkg, frozenset())
    ]
    assert not violations


def test_src_cross_package_imports_target_public_surfaces():
    '''
    Given: All Python modules under `src/landseg/`.
    When: Inspecting cross-package `landseg.*` imports via AST.
    Then: Every cross-package import targets a 2-segment `landseg.<pkg>`.
    '''
    violations = [
        f'{rel}: {mod}'
        for rel, _, mod, parts in _iter_src_cross_pkg_imports()
        if len(parts) >= 3
    ]
    assert not violations


# ----- boundary wall purity guards
def test_package_boundary_walls():
    '''
    Given: Pure boundary packages (`core`, `configs`, `models`,
        `adapters`, `visual`, `study`, `testing`).
    When: Inspecting runtime imports across AST outside `TYPE_CHECKING`.
    Then: Forbidden heavyweight or cross-layer libraries are absent.
    '''
    violations: list[str] = []
    for pkg, forbidden in _WALL_FORBIDDEN.items():
        for py_fpath in _src_py_files(pkg):
            tree = _parse_file(py_fpath)
            for mod in _iter_runtime_imports(tree):
                if mod.split('.')[0] in forbidden:
                    violations.append(f'{_rel(py_fpath)}: {mod}')
    assert not violations


# ----- artifact path ownership and notebook guards
def test_no_glob_in_visual_mlops_or_notebooks():
    '''
    Given: `visual`, `mlops`, and all repository notebooks.
    When: Scanning source text for `glob(`.
    Then: Zero ad-hoc globbing remains in any of those targets.
    '''
    targets: list[pathlib.Path] = []
    for pkg in _NO_GLOB_PACKAGES:
        targets.extend(_src_py_files(pkg))
    for nb_name in _ALL_NOTEBOOKS:
        targets.append(_NOTEBOOKS_ROOT / nb_name)
    hits = [
        str(_rel(p))
        for p in targets
        if 'glob(' in _read_text(p)
    ]
    assert hits == []


@pytest.mark.parametrize(
    'rule',
    _CONFINED_SUBSTRINGS.values(),
    ids=_CONFINED_SUBSTRINGS.keys(),
)
def test_artifact_substring_patterns_confined(rule: _SubstringRule):
    '''
    Given: All source files under `src/landseg/`.
    When: Scanning source text for restricted path or glob substrings.
    Then: Occurrences stay confined to the owning `landseg` packages.
    '''
    allowed_roots = tuple(_SRC_ROOT / pkg for pkg in rule.allowed_pkgs)
    violations: list[str] = []
    for py_fpath in _src_py_files():
        if any(py_fpath.is_relative_to(root) for root in allowed_roots):
            continue
        content = _read_text(py_fpath)
        for pat in rule.patterns:
            if pat in content:
                violations.append(f'{_rel(py_fpath)}: {pat}')
    assert not violations


@pytest.mark.parametrize(
    'restricted',
    _CONFINED_LITERALS.values(),
    ids=_CONFINED_LITERALS.keys(),
)
def test_artifact_string_literals_confined(restricted: frozenset[str]):
    '''
    Given: All source files under `src/landseg/`.
    When: Inspecting AST string constants for artifact filenames.
    Then: Restricted string literals appear only inside `artifacts`.
    '''
    allowed_root = _SRC_ROOT / 'artifacts'
    violations: list[str] = []
    for py_fpath in _src_py_files():
        if py_fpath.is_relative_to(allowed_root):
            continue
        for node in ast.walk(_parse_file(py_fpath)):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in restricted
            ):
                violations.append(f'{_rel(py_fpath)}: {node.value!r}')
    assert not violations


@pytest.mark.parametrize('nb_name', _ALL_NOTEBOOKS)
def test_notebook_import_boundaries_and_structure(nb_name: str):
    '''
    Given: A notebook JSON document under `notebooks/`.
    When: Parsing code cells via AST for imports and aliases.
    Then: Enforce 2-segment facades, study walls, and no `np`/`pd`.
    '''
    nb_fpath = _NOTEBOOKS_ROOT / nb_name
    assert nb_fpath.is_file()
    nb = json.loads(_read_text(nb_fpath))
    assert nb['nbformat'] == 4
    assert nb['cells']

    imported_landseg: list[str] = []
    alias_violations: list[str] = []
    for cell in nb['cells']:
        if cell.get('cell_type') != 'code':
            continue
        tree = ast.parse(''.join(cell.get('source', [])))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (alias.name, alias.asname) in _FORBIDDEN_ALIASES:
                        alias_violations.append(
                            f'{alias.name} as {alias.asname}'
                        )
            for mod in _node_import_names(node):
                if mod.startswith('landseg'):
                    imported_landseg.append(mod)

    assert not alias_violations
    assert imported_landseg
    deep = [
        m
        for m in imported_landseg
        if len(m.split('.')) >= 3 and m not in _ALLOWED_TEST_FACADES
    ]
    assert not deep
    if nb_name in _STUDY_NOTEBOOKS:
        disallowed = [
            m for m in imported_landseg if m not in _ALLOWED_NOTEBOOK_IMPORTS
        ]
        assert not disallowed


# ----- lazy package export guards
@pytest.mark.slow
def test_package_lazy_imports():
    '''
    Given: All package modules in `landseg` implementing lazy `__getattr__`.
    When: Accessing every symbol declared in `__all__`.
    Then: Resolve attributes and raise `AttributeError` on invalid.
    '''
    modules = _discover_lazy_modules()
    assert modules
    failures: list[str] = []
    for module in modules:
        if not hasattr(module, '__all__'):
            failures.append(f'{module.__name__}: missing __all__')
            continue
        for symbol in module.__all__:
            if getattr(module, symbol, _MISSING) is _MISSING:
                failures.append(
                    f'{module.__name__}: failed to resolve {symbol!r}'
                )
        try:
            _ = getattr(module, '_non_existent_invalid_symbol_')
        except AttributeError as err:
            if 'has no attribute' not in str(err):
                failures.append(
                    f'{module.__name__}: unexpected AttributeError {err}'
                )
        else:
            failures.append(
                f'{module.__name__}: missing AttributeError for invalid symbol'
            )
    assert not failures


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
                        violations.append(str(_rel(init_fpath)))
    assert not violations


# ----- repository convention guards
def test_crown_copyright_header_present():
    '''
    Given: All Python files in `src/landseg/`, `scripts/`, and `tests/`.
    When: Reading the first 20 lines of each file.
    Then: Every file carries the Ontario Crown Copyright header block.
    '''
    violations: list[str] = []
    for py_fpath in _iter_repo_python_files():
        lines = _read_text(py_fpath).splitlines()
        if len(lines) < 20 or _CROWN_MARKER not in lines[1]:
            violations.append(str(_rel(py_fpath)))
    assert not violations


def test_test_files_under_line_ceiling():
    '''
    Given: All `test_*.py` modules under `tests/`.
    When: Counting physical lines per test file.
    Then: Keep every test module strictly under 1,000 lines.
    '''
    violations: list[str] = []
    for py_fpath in _test_module_files():
        line_count = len(_read_text(py_fpath).splitlines())
        if line_count >= _MAX_TEST_FILE_LINES:
            violations.append(f'{_rel(py_fpath)}: {line_count} lines')
    assert not violations


def test_no_abbreviated_numpy_or_pandas_aliases():
    '''
    Given: All Python files in `src/landseg/`, `scripts/`, and `tests/`.
    When: Inspecting AST `import` statements.
    Then: Zero files alias `numpy as np` or `pandas as pd`.
    '''
    violations: list[str] = []
    for py_fpath in _iter_repo_python_files():
        for node in ast.walk(_parse_file(py_fpath)):
            if not isinstance(node, ast.Import):
                continue
            for alias in node.names:
                if (alias.name, alias.asname) in _FORBIDDEN_ALIASES:
                    violations.append(
                        f'{_rel(py_fpath)}: {alias.name} as {alias.asname}'
                    )
    assert not violations


def test_no_script_local_pytest_fixtures():
    '''
    Given: All `test_*.py` files under `tests/`.
    When: Inspecting function decorators via AST.
    Then: Zero `@pytest.fixture` definitions appear outside `conftest.py`.
    '''
    violations: list[str] = []
    for py_fpath in _test_module_files():
        for node in ast.walk(_parse_file(py_fpath)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if 'fixture' in ast.unparse(dec):
                        violations.append(f'{_rel(py_fpath)}:{node.name}')
    assert not violations


def test_all_tests_have_given_when_then_docstrings():
    '''
    Given: All `test_*` functions under `tests/`.
    When: Inspecting function docstrings via AST.
    Then: Every test function documents `Given`, `When`, and `Then`.
    '''
    violations: list[str] = []
    for py_fpath in _test_module_files():
        for node in ast.walk(_parse_file(py_fpath)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith('test_'):
                    doc = (ast.get_docstring(node) or '').lower()
                    if not all(kw in doc for kw in ('given', 'when', 'then')):
                        violations.append(f'{_rel(py_fpath)}:{node.name}')
    assert not violations


# ----- test and script boundary surface guards
def test_unit_suite_directory_layout():
    '''
    Given: Subdirectories under `tests/unit/`.
    When: Comparing unit subdirectories against `_UNIT_SUBDIRS`.
    Then: Exact subsystem directory layout matches expectations.
    '''
    unit_root = _TESTS_ROOT / 'unit'
    actual_subdirs = {
        p.name
        for p in unit_root.iterdir()
        if p.is_dir() and p.name != '__pycache__'
    }
    assert actual_subdirs == _UNIT_SUBDIRS


def test_tests_avoid_protected_access():
    '''
    Given: All test suites, conftest modules, and fixtures under `tests/`.
    When: Scanning for `protected-access` pragmas and external `._` lookups.
    Then: Zero protected-access suppressions or private lookups appear.
    '''
    violations: list[str] = []
    for py_fpath in _iter_guarded_test_files():
        rel = _rel(py_fpath)
        if 'protected-access' in _read_text(py_fpath):
            violations.append(f'{rel}: protected-access pragma')
        if py_fpath.name == '__init__.py':
            continue
        for node in ast.walk(_parse_file(py_fpath)):
            if _is_external_private_attr(node):
                violations.append(
                    f'{rel}:{node.lineno}: private attr {node.attr}'
                )
    assert not violations


def test_tests_enforce_import_boundaries():
    '''
    Given: All non-init test and fixture modules under `tests/`.
    When: Inspecting `landseg.*` imports via AST.
    Then: Imports stay confined to top facades or own-subsystem packages.
    '''
    violations: list[str] = []
    for py_fpath in _iter_guarded_test_files():
        if py_fpath.name == '__init__.py':
            continue
        rel = _rel(py_fpath)
        own_pkg = _suite_own_package(py_fpath.relative_to(_TESTS_ROOT).parts)
        for mod in _iter_landseg_imports(_parse_file(py_fpath)):
            violation = _check_test_import(rel, mod, own_pkg)
            if violation is not None:
                violations.append(violation)
    assert not violations


def test_scripts_enforce_import_boundaries():
    '''
    Given: All Python modules under `scripts/`.
    When: Inspecting `landseg.*` imports via AST.
    Then: Imports stay confined to top-level public facades.
    '''
    violations: list[str] = []
    for py_fpath in _script_py_files():
        rel = _rel(py_fpath)
        for mod in _iter_landseg_imports(_parse_file(py_fpath)):
            violation = _check_test_import(rel, mod, None)
            if violation is not None:
                violations.append(violation)
    assert not violations


# ----- private helpers
def _rel(fpath: pathlib.Path) -> pathlib.Path:
    '''Return a repository-relative path for violation reporting.'''
    return fpath.relative_to(_REPO_ROOT)


@functools.lru_cache(maxsize=None)
def _read_text(py_fpath: pathlib.Path) -> str:
    '''Read and cache UTF-8 source text for a file path.'''
    return py_fpath.read_text(encoding='utf-8')


@functools.lru_cache(maxsize=None)
def _parse_file(py_fpath: pathlib.Path) -> ast.Module:
    '''Parse and cache an AST module for a Python source file.'''
    return ast.parse(_read_text(py_fpath))


@functools.lru_cache(maxsize=None)
def _src_py_files(pkg: str | None = None) -> tuple[pathlib.Path, ...]:
    '''Return sorted Python files under `src/landseg/` or a package.'''
    root = _SRC_ROOT if pkg is None else _SRC_ROOT / pkg
    return tuple(sorted(root.rglob('*.py')))


@functools.lru_cache(maxsize=None)
def _script_py_files() -> tuple[pathlib.Path, ...]:
    '''Return sorted Python files under `scripts/`.'''
    return tuple(sorted(_SCRIPTS_ROOT.rglob('*.py')))


@functools.lru_cache(maxsize=None)
def _test_module_files() -> tuple[pathlib.Path, ...]:
    '''Return sorted `test_*.py` modules under `tests/`.'''
    return tuple(sorted(_TESTS_ROOT.rglob('test_*.py')))


def _iter_repo_python_files() -> list[pathlib.Path]:
    '''Return Python files across `src/`, `scripts/`, and `tests/`.'''
    return [
        *_src_py_files(),
        *_script_py_files(),
        *sorted(_TESTS_ROOT.rglob('*.py')),
    ]


def _iter_guarded_test_files() -> list[pathlib.Path]:
    '''Return all Python files under `tests/` except this guard module.'''
    return [
        p
        for p in sorted(_TESTS_ROOT.rglob('*.py'))
        if p.resolve() != _SELF_PATH
    ]


def _discover_lazy_modules() -> list[types.ModuleType]:
    '''Discover package modules in `landseg` defining `__getattr__`.'''
    modules = [landseg] if '__getattr__' in landseg.__dict__ else []
    prefix = landseg.__name__ + '.'
    for _, modname, ispkg in pkgutil.walk_packages(landseg.__path__, prefix):
        if ispkg:
            mod = importlib.import_module(modname)
            if '__getattr__' in mod.__dict__ and hasattr(mod, '__all__'):
                modules.append(mod)
    return modules


def _node_import_names(node: ast.AST) -> list[str]:
    '''Extract module names imported by a single AST import node.'''
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
        if node.module == 'landseg':
            return [
                f'landseg.{alias.name}'
                for alias in node.names
                if alias.name != '*'
            ]
        return [node.module]
    return []


def _iter_runtime_imports(node: ast.AST) -> list[str]:
    '''Collect runtime module imports across AST skipping `TYPE_CHECKING`.'''
    found: list[str] = []
    for child in ast.iter_child_nodes(node):
        if (isinstance(child, ast.If) and
            'TYPE_CHECKING' in ast.unparse(child.test)
        ):
            continue
        found.extend(_node_import_names(child))
        found.extend(_iter_runtime_imports(child))
    return found


def _iter_landseg_imports(tree: ast.Module) -> list[str]:
    '''Return all `landseg.*` module names imported anywhere in an AST.'''
    found: list[str] = []
    for node in ast.walk(tree):
        for mod in _node_import_names(node):
            if mod.startswith('landseg.'):
                found.append(mod)
    return found


def _iter_src_cross_pkg_imports() -> list[tuple[
    pathlib.Path,
    str,
    str,
    list[str],
]]:
    '''Collect cross-package `landseg.*` imports under `src/landseg/`.'''
    found: list[tuple[pathlib.Path, str, str, list[str]]] = []
    for py_fpath in _src_py_files():
        rel = py_fpath.relative_to(_SRC_ROOT)
        if len(rel.parts) < 2:
            continue
        pkg = rel.parts[0]
        for mod in _iter_landseg_imports(_parse_file(py_fpath)):
            parts = mod.split('.')
            target = parts[1]
            if target != pkg and not target.startswith('_'):
                found.append((rel, pkg, mod, parts))
    return found


def _is_external_private_attr(
    node: ast.AST,
) -> typing.TypeGuard[ast.Attribute]:
    '''Return `True` for single-underscore attribute access off `self`/`cls`.'''
    return (
        isinstance(node, ast.Attribute)
        and node.attr.startswith('_')
        and not node.attr.startswith('__')
        and not (
            isinstance(node.value, ast.Name)
            and node.value.id in {'self', 'cls'}
        )
    )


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
) -> str | None:
    '''Validate a single `landseg.*` import against test boundary rules.'''
    parts = mod.split('.')
    if len(parts) < 3 or mod in _ALLOWED_TEST_FACADES:
        return None
    if own_pkg is not None and parts[1] == own_pkg:
        pkg_init = _SRC_ROOT.joinpath(*parts[1:]) / '__init__.py'
        if pkg_init.is_file():
            return None
    return f'{rel}: deep import {mod}'
