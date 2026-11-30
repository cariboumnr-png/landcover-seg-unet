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
Upstream lineage diagnostic checks.

Verifies that upstream pipeline targets have produced the reports,
manifests, and artifacts a downstream target depends on, and inspects
ETL run ledgers for pending batches and run history.

Every check returns a `ProbeResult` and performs no side effects.

Public APIs:
    - `baseline_anchor_ready`: Verify sweep baseline catalog anchor.
    - `pending_harmonization`: Detect already-harmonized input dataset.
    - `pending_ingestion`: Detect harmonization batches awaiting ingest.
    - `required_artifacts`: Verify required artifact files exist.
    - `run_history`: Summarize a run manifest's status counts.
    - `sweep_source_ready`: Verify promotion source sweep summary.
    - `upstream_manifest`: Verify an upstream runs manifest has runs.
    - `upstream_report`: Verify an upstream target report succeeded.
'''

# standard imports
import pathlib
# local imports
import landseg.artifacts as artifacts
import landseg.execution.preflight.context as context
import landseg.execution.preflight.schema as schema
import landseg.session as session


# ----- constants
_CATEGORY = schema.ProbeCategory.LINEAGE


# ----- public functions
def upstream_report(
    report_fpath: pathlib.Path,
    upstream_target: str,
    pid: str = 'upstream_report',
    *,
    expected_status: str = 'SUCCESS',
) -> schema.ProbeResult:
    '''
    Verify an upstream pipeline report exists with expected status.

    Args:
        report_fpath:
            Path to the upstream pipeline report JSON file.
        upstream_target:
            Identifier of the required upstream pipeline stage.
        pid:
            Probe identifier for the returned result.
        expected_status:
            Required status string in the upstream report.

    Returns:
        schema.ProbeResult:
            Lineage validation outcome for the upstream report.
    '''
    if not report_fpath.is_file():
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" report not found at: '
                f'{report_fpath}'
            ),
            details={
                'upstream_target': upstream_target,
                'report_fpath': str(report_fpath),
                'expected_status': expected_status,
            },
        )

    try:
        data = artifacts.Controller[dict](report_fpath).fetch()
    except artifacts.ArtifactError as err:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" report is unreadable '
                f'at: {report_fpath} ({err})'
            ),
            details={
                'upstream_target': upstream_target,
                'report_fpath': str(report_fpath),
                'error': str(err),
            },
        )

    status_val = data.get('status')
    if status_val != expected_status:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" status is '
                f'"{status_val}", not "{expected_status}". '
                f'Please re-run "{upstream_target}" successfully first.'
            ),
            details={
                'upstream_target': upstream_target,
                'report_fpath': str(report_fpath),
                'actual_status': status_val,
                'expected_status': expected_status,
            },
        )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=f'Upstream "{upstream_target}" prerequisites verified.',
        details={
            'upstream_target': upstream_target,
            'report_fpath': str(report_fpath),
            'status': status_val,
        },
    )


def upstream_manifest(
    manifest_fpath: pathlib.Path,
    upstream_target: str,
    pid: str = 'upstream_manifest',
    *,
    min_success_runs: int = 1,
) -> schema.ProbeResult:
    '''
    Verify an upstream runs manifest has enough successful runs.

    Args:
        manifest_fpath:
            Path to the upstream runs manifest JSON file.
        upstream_target:
            Identifier of the required upstream pipeline stage.
        pid:
            Probe identifier for the returned result.
        min_success_runs:
            Minimum number of successful runs required to pass.

    Returns:
        schema.ProbeResult:
            Lineage validation outcome for the upstream manifest.
    '''
    if not manifest_fpath.is_file():
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" runs manifest '
                f'not found at: {manifest_fpath}'
            ),
            details={
                'upstream_target': upstream_target,
                'manifest_fpath': str(manifest_fpath),
            },
        )

    try:
        data = artifacts.Controller[dict](manifest_fpath).fetch()
    except artifacts.ArtifactError as err:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" runs manifest is '
                f'unreadable at: {manifest_fpath} ({err})'
            ),
            details={
                'upstream_target': upstream_target,
                'manifest_fpath': str(manifest_fpath),
                'error': str(err),
            },
        )

    records = [v for v in (data or {}).values() if isinstance(v, dict)]
    success_count = sum(1 for r in records if r.get('status') == 'SUCCESS')
    if success_count < min_success_runs:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" has no successful '
                f'runs recorded in {manifest_fpath}.'
            ),
            details={
                'upstream_target': upstream_target,
                'manifest_fpath': str(manifest_fpath),
                'total_runs': len(records),
                'successful_runs': success_count,
            },
        )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=(
            f'Upstream pipeline "{upstream_target}" manifest verified '
            f'({success_count} successful run(s)).'
        ),
        details={
            'upstream_target': upstream_target,
            'manifest_fpath': str(manifest_fpath),
            'successful_runs': success_count,
        },
    )


def required_artifacts(
    file_paths: list[pathlib.Path],
    upstream_target: str,
    pid: str = 'required_artifacts',
) -> schema.ProbeResult:
    '''
    Verify that required upstream artifact files exist on disk.

    Args:
        file_paths:
            Artifact file paths required from the upstream stage.
        upstream_target:
            Identifier of the upstream stage producing the files.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Lineage validation outcome for artifact existence.
    '''
    missing = [str(fp) for fp in file_paths if not fp.exists()]
    if missing:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message=(
                f'Upstream pipeline "{upstream_target}" has not produced '
                f'required artifacts. Missing: {", ".join(missing)}'
            ),
            details={
                'upstream_target': upstream_target,
                'missing_files': missing,
            },
        )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=f'Required artifacts verified for "{upstream_target}".',
        details={
            'upstream_target': upstream_target,
            'checked_files': [str(fp) for fp in file_paths],
        },
    )


def run_history(
    manifest_fp: pathlib.Path,
    pid: str,
) -> schema.ProbeResult:
    '''
    Summarize status counts recorded in a run history manifest.

    Args:
        manifest_fp:
            Path to the run history manifest JSON file.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Lineage summary probe containing run status counts.
    '''
    mfst_str = str(manifest_fp.resolve())
    try:
        mfst = artifacts.Controller[dict](manifest_fp).fetch(missing_ok=True)
    except artifacts.ArtifactError as err:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message='Error reading run history manifest',
            details={'path': mfst_str, 'error': str(err)},
        )

    if not mfst:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.PASS,
            message='Read run history manifest with 0 runs',
            details={'path': mfst_str, 'runs': 'empty'},
        )

    def _count(status: str) -> int:
        return sum(1 for m in mfst.values() if m.get('status') == status)

    total = len(mfst)
    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=(
            f'Read run history manifest with {total} total runs '
            f'with {_count("SUCCESS")} success runs'
        ),
        details={
            'path': mfst_str,
            'total_runs': total,
            'successful_runs': _count('SUCCESS'),
            'skipped_runs': _count('SKIPPED'),
            'failed_runs': _count('FAILED'),
        },
    )


def pending_harmonization(
    ctx: context.InspectionContext,
    pid: str = 'harmonized_dataset',
) -> schema.ProbeResult:
    '''
    Detect whether the configured dataset is already harmonized.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Lineage probe warning if dataset was already harmonized.
    '''
    paths = ctx.paths
    harmonize_mfst = paths.data_harmonization.runs_manifest
    try:
        harmonization_runs = artifacts.Controller[dict](harmonize_mfst).fetch()
    except artifacts.ArtifactError:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.PASS,
            message='Harmonization has not been run',
        )

    dataset_manifest = ctx.config.data.harmonization.dataset_manifest
    manifest_path_str = str(pathlib.Path(dataset_manifest).resolve())
    for record in (harmonization_runs or {}).values():
        if (
            record.get('source_dataset_manifest') == manifest_path_str and
            record.get('status') == 'SUCCESS'
        ):
            return schema.ProbeResult(
                pid=pid,
                category=_CATEGORY,
                status=schema.ProbeStatus.WARN,
                message=(
                    f'Provided dataset already harmonized from run '
                    f'<{record.get("run_uid")}>'
                ),
                details={
                    'dataset_manifest_fpath': manifest_path_str,
                    'target_harmonization_run_uid': record.get('run_uid'),
                },
            )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=f'Dataset from {manifest_path_str} not yet harmonized',
    )


def pending_ingestion(
    ctx: context.InspectionContext,
    pid: str = 'pending_ingestion',
    *,
    desire_pending: bool = True,
) -> schema.ProbeResult:
    '''
    Detect harmonization batches awaiting ingestion.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.
        desire_pending:
            Whether pending batches are expected (pass vs warn).

    Returns:
        schema.ProbeResult:
            Lineage probe reporting pending harmonization batches.
    '''
    paths = ctx.paths
    harmonize_mfst = paths.data_harmonization.runs_manifest
    ingest_mfst = paths.data_ingestion.runs_manifest
    Ctrl = artifacts.Controller[dict]

    try:
        harmonization_runs = Ctrl(harmonize_mfst).fetch()
    except artifacts.ArtifactError:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.FAIL,
            message='Unable to resolve pending batches',
            details={
                'harmonization_run_manifest': str(harmonize_mfst.resolve()),
                'ingestion_run_manifest': str(ingest_mfst.resolve()),
            },
        )

    harmonization_uids = {
        v.get('run_uid') for v in harmonization_runs.values()
        if v.get('status') == 'SUCCESS'
    }

    try:
        ingestion_runs = Ctrl(ingest_mfst).fetch()
        ingested_uids = {
            v.get('harmonization_run_uid') for v in ingestion_runs.values()
            if v.get('status') == 'SUCCESS'
        }
    except artifacts.ArtifactError:
        ingested_uids = set()

    pending = harmonization_uids - ingested_uids

    match bool(pending), desire_pending:
        case True, True: status = schema.ProbeStatus.PASS
        case True, False: status = schema.ProbeStatus.WARN
        case False, True: status = schema.ProbeStatus.WARN
        case False, False: status = schema.ProbeStatus.PASS

    if pending:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=status,
            message=f'{len(pending)} batches pending ingestion',
            details={'pending_run_ids': sorted(pending)},
        )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=status,
        message='Harmonization ledger up to date; nothing to ingest',
    )


def baseline_anchor_ready(
    ctx: context.InspectionContext,
    pid: str = 'baseline_anchor',
) -> schema.ProbeResult:
    '''
    Verify an optional `baseline_entry_id` anchor for `study-sweep`.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Lineage probe verifying catalog entry existence and dataset
            digest compatibility (`AC-8`).
    '''
    entry_id = ctx.config.study.sweep.baseline_entry_id
    if entry_id is None:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.PASS,
            message='No baseline anchor configured (standalone sweep).',
        )

    try:
        entry_fp = ctx.paths.catalog.entry_fpath(entry_id)
    except (ValueError, artifacts.ArtifactError) as err:
        return _fail_lineage(pid, f'Invalid baseline anchor path: {err}')

    if not entry_fp.is_file():
        return _fail_lineage(
            pid,
            f'Baseline catalog entry {entry_id!r} not found at: {entry_fp}',
            entry_id=entry_id,
            entry_fpath=str(entry_fp),
        )

    try:
        entry_data = artifacts.Controller[dict](entry_fp).fetch()
    except artifacts.ArtifactError as err:
        return _fail_lineage(
            pid,
            f'Baseline catalog entry {entry_id!r} unreadable: {err}',
            entry_id=entry_id,
        )

    return _verify_anchor_payload(ctx, pid=pid, entry_id=entry_id, data=entry_data)


def sweep_source_ready(
    ctx: context.InspectionContext,
    pid: str = 'sweep_source',
) -> schema.ProbeResult:
    '''
    Verify an optional `source_sweep_study` summary for `study-baseline`.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Lineage probe verifying `SweepSummary` presence and
            completed trial availability (`AC-8`).
    '''
    study_name = ctx.config.study.baseline.source_sweep_study
    if study_name is None:
        return schema.ProbeResult(
            pid=pid,
            category=_CATEGORY,
            status=schema.ProbeStatus.PASS,
            message='No source sweep configured (standalone baseline).',
        )

    try:
        summary_fp = ctx.paths.sweeps.summary(study_name)
    except (ValueError, artifacts.ArtifactError) as err:
        return _fail_lineage(pid, f'Invalid source sweep path: {err}')

    if not summary_fp.is_file():
        return _fail_lineage(
            pid,
            f'Source sweep summary for {study_name!r} not found at: '
            f'{summary_fp}',
            study_name=study_name,
            summary_fpath=str(summary_fp),
        )

    try:
        summary_data = artifacts.Controller[dict](
            summary_fp,
            schema_id='sweep_summary/v0.1.0',
        ).fetch()
    except artifacts.ArtifactError as err:
        return _fail_lineage(
            pid,
            f'Source sweep summary {study_name!r} unreadable: {err}',
            study_name=study_name,
        )

    return _verify_sweep_source_payload(
        ctx,
        pid=pid,
        study_name=study_name,
        data=summary_data,
    )


# ----- private helpers
def _fail_lineage(
    pid: str,
    message: str,
    **details: object,
) -> schema.ProbeResult:
    '''Build a failing `LINEAGE` probe result.'''
    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.FAIL,
        message=message,
        details=dict(details),
    )


def _verify_anchor_payload(
    ctx: context.InspectionContext,
    *,
    pid: str,
    entry_id: str,
    data: dict | None,
) -> schema.ProbeResult:
    '''Verify anchor metric and prepared dataset digests when present.'''
    if not isinstance(data, dict):
        return _fail_lineage(pid, f'Invalid anchor payload for {entry_id!r}')

    sweep_cfg = ctx.config.study.sweep
    if (
        not sweep_cfg.inherit_baseline
        and data.get('selection_metric') != sweep_cfg.selection_metric
    ):
        return _fail_lineage(
            pid,
            f'Sweep selection_metric {sweep_cfg.selection_metric!r} does not '
            f'match anchor {entry_id!r} ({data.get("selection_metric")!r})',
        )

    try:
        prep_paths = ctx.paths.data_preparation
    except ValueError:
        prep_paths = None

    if (
        prep_paths is not None
        and prep_paths.splits_prepared_blocks.is_file()
        and prep_paths.schema.is_file()
    ):
        active_id = session.compute_data_identity(prep_paths)
        if active_id != data.get('data_identity'):
            return _fail_lineage(
                pid,
                f'Prepared dataset digests differ from anchor {entry_id!r}',
                entry_id=entry_id,
            )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=f'Baseline anchor "{entry_id}" verified.',
        details={'entry_id': entry_id},
    )


def _verify_sweep_source_payload(
    ctx: context.InspectionContext,
    *,
    pid: str,
    study_name: str,
    data: dict | None,
) -> schema.ProbeResult:
    '''Verify completed trial availability on `SweepSummary` payload.'''
    if not isinstance(data, dict):
        return _fail_lineage(pid, f'Invalid sweep summary for {study_name!r}')

    ranked = data.get('ranked_trials')
    if not isinstance(ranked, list) or not ranked:
        return _fail_lineage(
            pid,
            f'Source sweep {study_name!r} has zero completed trials to promote',
            study_name=study_name,
        )

    req_trial = ctx.config.study.baseline.source_trial_number
    if req_trial is not None and not any(
        int(item.get('trial_number', -1)) == req_trial
        for item in ranked
        if isinstance(item, dict)
    ):
        return _fail_lineage(
            pid,
            f'Source trial {req_trial} not found among completed trials in '
            f'{study_name!r}',
            study_name=study_name,
            trial_number=req_trial,
        )

    return schema.ProbeResult(
        pid=pid,
        category=_CATEGORY,
        status=schema.ProbeStatus.PASS,
        message=(
            f'Source sweep "{study_name}" verified '
            f'({len(ranked)} completed trial(s)).'
        ),
        details={'study_name': study_name, 'completed_trials': len(ranked)},
    )
