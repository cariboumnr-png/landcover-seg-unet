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

'''
Terminal formatting and report artifact export for pre-flight readiness.

Provides ASCII dashboard rendering for console output and flat JSON
artifact persistence under the experiment preflight directory.

Public APIs:
    - `export_preflight_report`: Persist pre-flight JSON artifact.
    - `format_preflight_report`: Render formatted terminal dashboard.
'''

# standard imports
import datetime
import pathlib
import uuid
# local imports
import landseg._constants as c
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.preflight.schema as schema


# ----- constants
MAX_WIDTH = 120
HEADER_ROW = f' {"CATEGORY":<15}{"PROBE ID":<30}{"STATUS":<9}{"DETAILS"}'
MSG_MAX_LEN = MAX_WIDTH - 15 - 30 - 9 - 3 # 3 for the trailing '...'


# ----- public functions
def format_preflight_report(
    results: schema.PreflightResult | list[schema.PreflightResult],
) -> str:
    '''
    Format pre-flight inspection results into a terminal dashboard.

    Args:
        results:
            Single `PreflightResult` or list of `PreflightResult`
            instances.

    Returns:
        str:
            Formatted terminal dashboard text.
    '''
    result_list = results if isinstance(results, list) else [results]
    lns: list[str] = []
    sep = '=' * MAX_WIDTH
    thin_sep = '-' * MAX_WIDTH

    for result in result_list:
        lns.append(sep)
        header = f'PRE-FLIGHT READINESS CHECK: {result.target}'
        lns.append(f'{header:^{MAX_WIDTH}}')
        lns.append(sep)
        lns.append(HEADER_ROW)
        lns.append(thin_sep)

        for p in result.probes:
            m = p.message
            if len(m) > MSG_MAX_LEN:
                m = m[:MSG_MAX_LEN - 3] + '...'
            lns.append(f' {p.category:<15}{p.pid:<30}{p.status.value:<9}{m}')
        lns.append(sep)

        if result.telemetry:
            lns.append(' Telemetry:')
            for key, value in result.telemetry.items():
                lns.append(f'   - {key:<15}\t{value}')

        e_n = len(result.errors)
        w_n = len(result.warnings)
        lns.append(f' STATUS: {result.status} ({e_n} errors, {w_n} warnings)')
        lns.append(sep)

    if len(result_list) > 1:
        ready_n = sum(1 for r in result_list if r.is_ready)
        blocked_n = len(result_list) - ready_n
        lns.append(f' SYSTEM STATUS: {ready_n} READY | {blocked_n} BLOCKED')
        lns.append(sep)

    return '\n'.join(lns)


def export_preflight_report(
    results: schema.PreflightResult | list[schema.PreflightResult],
    root_config: configs.RootConfig,
    target: str,
    *,
    exp_root: pathlib.Path | None = None,
) -> tuple[pathlib.Path, str]:
    '''
    Export pre-flight report to a timestamped JSON artifact.

    Args:
        results:
            Single `PreflightResult` or list of `PreflightResult`
            instances.
        root_config:
            Hydra-composed root configuration.
        target:
            Selected target pipeline identifier.
        exp_root:
            Optional experiment root directory override.

    Returns:
        tuple[pathlib.Path, str]:
            Persisted report file path and generated timestamped UID.
    '''
    result_list = results if isinstance(results, list) else [results]

    now = datetime.datetime.now()
    uid = f'{now.strftime("%Y%m%d_%H%M%S_%f")}_{uuid.uuid4().hex[:6]}'

    effective_exp_root = _resolve_report_root(root_config, exp_root)
    report_dir = effective_exp_root / 'preflight'
    report_fp = report_dir / f'preflight_report_{uid}.json'
    report_dir.mkdir(parents=True, exist_ok=True)

    all_ready = all(r.is_ready for r in result_list)
    summary = _status_summary(result_list)

    artifacts.Controller[dict](report_fp).persist({
        'timestamp': now.strftime(c.TF_ISO8601),
        'uid': uid,
        'target': target,
        'status': 'READY' if all_ready else 'BLOCKED',
        'strict': bool(root_config.execution.preflight_strict_mode),
        'is_ready': all_ready,
        'summary': summary,
        'targets': [r.as_dict() for r in result_list],
    })

    return report_fp, uid


# ----- private helpers
def _resolve_report_root(
    root_config: configs.RootConfig,
    exp_root: pathlib.Path | None,
) -> pathlib.Path:
    '''
    Resolve where pre-flight reports are written.

    `exp_root` is optional; without it, reports live beside the most
    relevant configured stage root, falling back to the process CWD.
    '''
    if exp_root is not None:
        return pathlib.Path(exp_root)
    if root_config.execution.exp_root:
        return pathlib.Path(root_config.execution.exp_root)
    for value in (
        root_config.session.output_dpath,
        root_config.data.preparation.output_dpath,
        root_config.data.ingestion.output_dpath,
        root_config.data.harmonization.output_dpath,
        root_config.data.world_grid.output_dpath,
    ):
        if value:
            return pathlib.Path(value)
    return pathlib.Path.cwd()


def _status_summary(results: list[schema.PreflightResult]) -> dict[str, int]:
    '''Return aggregate probe status counts across all results.'''
    counts = {status: 0 for status in schema.ProbeStatus}
    for result in results:
        for probe in result.probes:
            counts[probe.status] += 1
    return {
        'total_probes': sum(counts.values()),
        'pass': counts[schema.ProbeStatus.PASS],
        'warn': counts[schema.ProbeStatus.WARN],
        'fail': counts[schema.ProbeStatus.FAIL],
        'skip': counts[schema.ProbeStatus.SKIP],
    }
