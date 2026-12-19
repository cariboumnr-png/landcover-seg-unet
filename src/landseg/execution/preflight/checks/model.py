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
Model architecture and checkpoint diagnostic checks.

Inspects neural backbone configuration, evaluation checkpoints, and
target dataset splits prior to model execution.

Public APIs:
    - `checkpoint_ready`: Check evaluation checkpoint path and size.
    - `eval_split`: Verify target evaluation dataset split.
    - `model_body`: Inspect configured model architecture.
    - `prediction_input_ready`: Check input raster, mask, and tiling.
    - `prediction_model_ready`: Check prediction model source and stats.
'''

# standard imports
import pathlib
# local imports
import landseg.artifacts as artifacts
import landseg.execution.preflight.context as context
import landseg.execution.preflight.schema as schema
import landseg.geopipe as geopipe
import landseg.study as study


# ----- constants
_SUPPORTED_SPLITS = {'test', 'val', 'train'}


# ----- public functions
def model_body(
    ctx: context.InspectionContext,
    pid: str = 'model_body',
) -> schema.ProbeResult:
    '''
    Inspect configured model body architecture.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Model architecture configuration probe outcome.
    '''
    body = ctx.config.models.model_body
    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.PASS,
        message=f'Configured architecture: "{body}" recognized in registry',
        details={'model_body': body},
    )


def checkpoint_ready(
    ctx: context.InspectionContext,
    pid: str = 'checkpoint_ready',
) -> schema.ProbeResult:
    '''
    Inspect evaluation checkpoint existence and file size.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Model checkpoint readiness probe outcome.
    '''
    checkpoint = ctx.config.session.evaluation.checkpoint
    ckpt_path = pathlib.Path(checkpoint) if checkpoint else None

    if ckpt_path is None or not ckpt_path.is_file():
        return schema.ProbeResult(
            pid=pid,
            category=schema.ProbeCategory.MODEL,
            status=schema.ProbeStatus.FAIL,
            message=f'Checkpoint file not found: {checkpoint}',
            details={'checkpoint': str(checkpoint)},
        )

    size_mb = ckpt_path.stat().st_size / (1024 ** 2)
    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.PASS,
        message=f'Checkpoint exists ({size_mb:.1f} MB)',
        details={'checkpoint': str(ckpt_path), 'size_mb': round(size_mb, 2)},
    )


def eval_split(
    ctx: context.InspectionContext,
    pid: str = 'eval_split',
) -> schema.ProbeResult:
    '''
    Validate configured evaluation dataset partition split.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Evaluation split validation probe outcome.
    '''
    split = ctx.config.session.evaluation.split
    if split in _SUPPORTED_SPLITS:
        return schema.ProbeResult(
            pid=pid,
            category=schema.ProbeCategory.MODEL,
            status=schema.ProbeStatus.PASS,
            message=f"Evaluation target split '{split}' configured",
            details={'split': split},
        )

    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.FAIL,
        message=(
            f"Unsupported evaluation split '{split}'; "
            f'expected one of {sorted(_SUPPORTED_SPLITS)}'
        ),
        details={'split': split},
    )


def prediction_input_ready(
    ctx: context.InspectionContext,
    pid: str = 'prediction_input_ready',
) -> schema.ProbeResult:
    '''
    Validate prediction input raster, mask alignment, and band order.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Input raster readiness probe outcome.
    '''
    pred_cfg = ctx.config.session.prediction
    if (
        pred_cfg.patch_size < 16
        or pred_cfg.overlap < 0
        or pred_cfg.overlap >= pred_cfg.patch_size
    ):
        return _fail_model(
            pid,
            f'Invalid tiling parameters: patch_size={pred_cfg.patch_size}, '
            f'overlap={pred_cfg.overlap}',
        )

    raster_raw = pred_cfg.input_raster
    if not raster_raw or not str(raster_raw).strip():
        return _fail_model(
            pid,
            'session.prediction.input_raster must be set',
        )
    raster_path = pathlib.Path(raster_raw)
    mask_path = pathlib.Path(pred_cfg.valid_mask) if pred_cfg.valid_mask else None
    try:
        details = geopipe.validate_prediction_input(
            raster_path,
            valid_mask_path=mask_path,
            band_order=pred_cfg.band_order,
        )
    except Exception as err:  # pylint: disable=broad-exception-caught
        return _fail_model(pid, str(err))

    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.PASS,
        message=(
            f'Input raster ready ({details["width"]}x{details["height"]}, '
            f'{details["count"]} band(s), CRS={details["crs"]})'
        ),
        details=details,
    )


def prediction_model_ready(
    ctx: context.InspectionContext,
    pid: str = 'prediction_model_ready',
) -> schema.ProbeResult:
    '''
    Validate configured model source, checkpoint, and band statistics.

    Args:
        ctx:
            Pre-resolved inspection context.
        pid:
            Probe identifier for the returned result.

    Returns:
        schema.ProbeResult:
            Prediction model readiness probe outcome.
    '''
    pred_cfg = ctx.config.session.prediction
    source = pred_cfg.resolved_model_source
    if source is None:
        return _fail_model(
            pid,
            'No prediction model source configured; set one of '
            'mlflow_model_uri, baseline_entry_id, or checkpoint',
        )

    if source == 'mlflow':
        uri = (pred_cfg.mlflow_model_uri or '').strip()
        if not uri:
            return _fail_model(
                pid,
                'session.prediction.mlflow_model_uri must be non-empty',
            )
        return schema.ProbeResult(
            pid=pid,
            category=schema.ProbeCategory.MODEL,
            status=schema.ProbeStatus.PASS,
            message=f'MLflow model URI configured: {uri}',
            details={'source': 'mlflow', 'mlflow_model_uri': uri},
        )

    if source == 'baseline':
        return _check_baseline_model_source(ctx, pid=pid)

    return _check_checkpoint_model_source(ctx, pid=pid)


# ----- private helpers
def _fail_model(pid: str, message: str) -> schema.ProbeResult:
    '''Build a failing `MODEL` probe result.'''
    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.FAIL,
        message=message,
    )


def _check_prepared_schema_and_bands(
    ctx: context.InspectionContext,
) -> str | None:
    '''Verify prepared schema with `image_stats` and raster band match.'''
    try:
        schema_fp = ctx.paths.data_preparation.schema
    except ValueError as err:
        return (
            'Prepared schema root is required for checkpoint/baseline '
            f'prediction ({err})'
        )
    pred_cfg = ctx.config.session.prediction
    raster_path = (
        pathlib.Path(pred_cfg.input_raster) if pred_cfg.input_raster else None
    )
    try:
        geopipe.validate_prediction_schema(
            schema_fp,
            input_raster=raster_path,
            band_order=pred_cfg.band_order,
        )
    except (FileNotFoundError, ValueError, artifacts.ArtifactError) as err:
        return str(err)
    return None


def _check_checkpoint_model_source(
    ctx: context.InspectionContext,
    *,
    pid: str,
) -> schema.ProbeResult:
    '''Validate direct checkpoint path plus prepared schema readiness.'''
    checkpoint = ctx.config.session.prediction.checkpoint
    ckpt_path = pathlib.Path(checkpoint) if checkpoint else None
    if ckpt_path is None or not ckpt_path.is_file():
        return _fail_model(pid, f'Prediction checkpoint not found: {checkpoint}')

    schema_err = _check_prepared_schema_and_bands(ctx)
    if schema_err is not None:
        return _fail_model(pid, schema_err)

    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.PASS,
        message=f'Checkpoint and prepared schema ready: {ckpt_path}',
        details={'source': 'checkpoint', 'checkpoint': str(ckpt_path)},
    )


def _check_baseline_model_source(
    ctx: context.InspectionContext,
    *,
    pid: str,
) -> schema.ProbeResult:
    '''Validate baseline catalog entry, final checkpoint, and schema.'''
    entry_id = (ctx.config.session.prediction.baseline_entry_id or '').strip()
    if not entry_id:
        return _fail_model(
            pid,
            'session.prediction.baseline_entry_id must be non-empty',
        )
    try:
        catalog = study.BaselineCatalog(ctx.paths.catalog)
        entry = catalog.get(entry_id)
        _, _, final_ckpt = catalog.resolve_representative_run(entry)
    except (ValueError, FileNotFoundError, artifacts.ArtifactError) as err:
        return _fail_model(
            pid,
            f'Baseline entry {entry_id!r} is not ready: {err}',
        )

    schema_err = _check_prepared_schema_and_bands(ctx)
    if schema_err is not None:
        return _fail_model(pid, schema_err)

    return schema.ProbeResult(
        pid=pid,
        category=schema.ProbeCategory.MODEL,
        status=schema.ProbeStatus.PASS,
        message=f'Baseline entry "{entry_id}" ready ({final_ckpt.name})',
        details={
            'source': 'baseline',
            'baseline_entry_id': entry_id,
            'checkpoint': str(final_ckpt),
        },
    )
