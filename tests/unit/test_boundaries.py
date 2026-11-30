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

'''Architectural boundary and path-ownership invariant checks (ADR-0070).'''

# standard imports
import ast
import json
import pathlib


# ----- module constants
_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / 'src' / 'landseg'
_NOTEBOOKS_ROOT = pathlib.Path(__file__).resolve().parents[2] / 'notebooks'


# ----- boundary tests
def test_visual_does_not_import_artifacts():
    '''
    Given: All Python modules inside `src/landseg/visual/`.
    When: Inspecting AST import nodes.
    Then: Zero imports reference `landseg.artifacts`.
    '''
    violations: list[str] = []
    for py_fpath in sorted((_SRC_ROOT / 'visual').rglob('*.py')):
        tree = ast.parse(py_fpath.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith('landseg.artifacts'):
                        violations.append(f'{py_fpath}: {alias.name}')
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                if mod.startswith('landseg.artifacts'):
                    violations.append(f'{py_fpath}: from {mod}')
    assert not violations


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
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        if py_fpath.is_relative_to(allowed_root):
            continue
        if 'run_record.json' in py_fpath.read_text(encoding='utf-8'):
            violations.append(str(py_fpath))
    assert not violations


def test_catalog_filenames_confined_to_artifacts():
    '''
    Given: All source files under `src/landseg/`.
    When: Inspecting AST string constants for `'index.json'` and
        `'entries'`.
    Then: Catalog path string literals appear only inside `artifacts`.
    '''
    allowed_root = _SRC_ROOT / 'artifacts'
    restricted = {'index.json', 'entries'}
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        if py_fpath.is_relative_to(allowed_root):
            continue
        tree = ast.parse(py_fpath.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in restricted
            ):
                violations.append(f'{py_fpath}: {node.value!r}')
    assert not violations


def test_sweep_filenames_confined_to_artifacts():
    '''
    Given: All source files under `src/landseg/`.
    When: Inspecting AST string constants for `'sweep_summary.json'`
        and `'trials.csv'`.
    Then: Sweep artifact filenames appear only inside `artifacts`
        (AC-1).
    '''
    allowed_root = _SRC_ROOT / 'artifacts'
    restricted = {'sweep_summary.json', 'trials.csv'}
    violations: list[str] = []
    for py_fpath in sorted(_SRC_ROOT.rglob('*.py')):
        if py_fpath.is_relative_to(allowed_root):
            continue
        tree = ast.parse(py_fpath.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in restricted
            ):
                violations.append(f'{py_fpath}: {node.value!r}')
    assert not violations


def test_configs_and_adapters_do_not_import_study_or_optuna():
    '''
    Given: All Python modules inside `configs/` and `adapters/`.
    When: Inspecting AST import nodes.
    Then: Zero imports reference `landseg.study` or `optuna` (AC-10).
    '''
    targets = [
        *sorted((_SRC_ROOT / 'configs').rglob('*.py')),
        *sorted((_SRC_ROOT / 'adapters').rglob('*.py')),
    ]
    forbidden = ('landseg.study', 'optuna')
    violations: list[str] = []
    for py_fpath in targets:
        tree = ast.parse(py_fpath.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden):
                        violations.append(f'{py_fpath}: {alias.name}')
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                if mod.startswith(forbidden):
                    violations.append(f'{py_fpath}: from {mod}')
    assert not violations


def test_study_does_not_import_mlops():
    '''
    Given: All Python modules inside `src/landseg/study/`.
    When: Inspecting AST import nodes.
    Then: Zero imports reference `landseg.mlops` (AC-10).
    '''
    violations: list[str] = []
    for py_fpath in sorted((_SRC_ROOT / 'study').rglob('*.py')):
        tree = ast.parse(py_fpath.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith('landseg.mlops'):
                        violations.append(f'{py_fpath}: {alias.name}')
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                if mod.startswith('landseg.mlops'):
                    violations.append(f'{py_fpath}: from {mod}')
    assert not violations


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


# ----- private helpers
def _assert_notebook_landseg_imports(nb_fpath: pathlib.Path) -> None:
    '''Assert notebook code cells parse and import only top facades.'''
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
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith('landseg'):
                        imported_landseg.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                if mod.startswith('landseg'):
                    imported_landseg.append(mod)

    assert imported_landseg
    disallowed = [m for m in imported_landseg if m not in allowed_landseg]
    assert not disallowed
