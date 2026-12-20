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
Strip-bounded overlap-blended tiled inference engine.

Accumulates weighted multi-head model logits in rolling `float32` row
strips so arbitrarily large rasters can be predicted in bounded RAM
without coupling `landseg.session` to `rasterio`.

Public APIs:
    - `StripPrediction`: Finalized horizontal prediction strip container.
    - `TiledInferenceEngine`: Batched overlap-blended inference engine.
'''

# standard imports
import contextlib
import dataclasses
import math
import typing
# third-party imports
import numpy
import torch
# local imports
import landseg.core as core
import landseg.runtime as runtime
import landseg.session.inference.blending as blending


# ----- private dataclasses
@dataclasses.dataclass(frozen=True)
class _PendingTile:
    '''Queued tile patch awaiting batched forward execution.'''
    row_off: int
    col_off: int
    valid_h: int
    valid_w: int
    patch: numpy.ndarray
    valid_mask: numpy.ndarray


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class StripPrediction:
    '''Finalized horizontal prediction strip ready for raster export.'''
    row_off: int
    height: int
    class_maps: dict[str, numpy.ndarray]
    confidence_maps: dict[str, numpy.ndarray]
    entropy_maps: dict[str, numpy.ndarray]


# ----- public classes
class TiledInferenceEngine:
    # pylint: disable=too-many-instance-attributes
    '''Batched sliding-window inference engine with strip accumulation.'''

    def __init__(  # pylint: disable=too-many-arguments
        self,
        model: core.MultiheadModelLike,
        *,
        raster_height: int,
        raster_width: int,
        patch_size: int,
        overlap: int = 0,
        blend_mode: str = 'hann',
        batch_size: int = 16,
        device: str = 'auto',
        use_amp: bool = True,
        active_heads: list[str] | None = None,
        class_index_offset: int = 1,
        nodata_value: int = 255,
        export_confidence: bool = False,
        export_entropy: bool = False,
    ) -> None:
        '''
        Initialize tiled inference engine and rolling strip buffers.

        Args:
            model:
                Multi-head model conforming to `core.MultiheadModelLike`.
            raster_height:
                Full output raster height in pixels.
            raster_width:
                Full output raster width in pixels.
            patch_size:
                Square input patch side length in pixels.
            overlap:
                Overlap between adjacent tile windows in pixels.
            blend_mode:
                Spatial blend kernel (`'hann'`, `'cosine'`, or
                `'center_crop'`).
            batch_size:
                Number of queued tiles per forward pass.
            device:
                Target execution device (`'auto'`, `'cpu'`, `'cuda'`,
                etc.).
            use_amp:
                Whether to enable device-aware automatic mixed precision.
            active_heads:
                Optional subset of head names to activate during passes.
            class_index_offset:
                Offset added to 0-based `argmax` predictions (`1` for
                1-based labels, `0` for raw 0-based indices).
            nodata_value:
                `uint8` fill value written on invalid pixels.
            export_confidence:
                Whether to emit max-softmax confidence maps.
            export_entropy:
                Whether to emit normalized Shannon entropy maps.

        Raises:
            ValueError:
                If dimensions, batch size, offset, or nodata are invalid.
        '''
        _validate_engine_params(
            raster_height=raster_height,
            raster_width=raster_width,
            batch_size=batch_size,
            class_index_offset=class_index_offset,
            nodata_value=nodata_value,
        )
        _validate_spatial_divisor(model, patch_size)
        self._model = model
        self._raster_height = int(raster_height)
        self._raster_width = int(raster_width)
        self._batch_size = int(batch_size)
        self._class_index_offset = int(class_index_offset)
        self._nodata_value = int(nodata_value)
        self._export_confidence = bool(export_confidence)
        self._export_entropy = bool(export_entropy)
        self._active_heads = list(active_heads) if active_heads else None

        self._device = runtime.resolve_device(device)
        self._amp_dtype = (
            runtime.resolve_amp_dtype(self._device) if use_amp else None
        )
        self._blend = blending.build_blend_window(
            patch_size,
            overlap,
            mode=blend_mode,
        )

        self._model.to(self._device)
        self._model.eval()
        self._heads_restricted = self._active_heads is not None
        if self._active_heads is not None:
            self._model.set_active_heads(self._active_heads)

        self._buf_start = 0
        self._last_row_off = 0
        self._logit_bufs: dict[str, numpy.ndarray] = {}
        self._weight_buf: numpy.ndarray | None = None
        self._valid_buf: numpy.ndarray | None = None
        self._pending: list[_PendingTile] = []

    def submit_tile(  # pylint: disable=too-many-arguments
        self,
        *,
        row_off: int,
        col_off: int,
        valid_h: int,
        valid_w: int,
        patch: numpy.ndarray,
        valid_mask: numpy.ndarray,
    ) -> list[StripPrediction]:
        '''
        Queue one normalized tile and emit any finalized row strips.

        Tiles must be submitted in non-decreasing `row_off` order so
        rows above the active `row_off` can be finalized safely.

        Args:
            row_off:
                Top row offset in the full raster.
            col_off:
                Left column offset in the full raster.
            valid_h:
                Unpadded tile height within raster bounds.
            valid_w:
                Unpadded tile width within raster bounds.
            patch:
                Normalized `float32` patch `(C, patch_size, patch_size)`.
            valid_mask:
                Boolean validity mask `(valid_h, valid_w)`.

        Returns:
            list[StripPrediction]:
                Zero or one finalized prediction strip.

        Raises:
            ValueError:
                If `row_off` decreases relative to prior submissions.
        '''
        if row_off < self._last_row_off:
            raise ValueError(
                f'Tiles must be submitted in non-decreasing row_off order: '
                f'got {row_off} after {self._last_row_off}'
            )
        self._last_row_off = int(row_off)
        self._pending.append(
            _PendingTile(
                row_off=int(row_off),
                col_off=int(col_off),
                valid_h=int(valid_h),
                valid_w=int(valid_w),
                patch=patch,
                valid_mask=valid_mask,
            )
        )
        if len(self._pending) < self._batch_size:
            return []

        self._execute_pending()
        complete_rows = self._last_row_off - self._buf_start
        return self._emit_rows(complete_rows)

    def __enter__(self) -> typing.Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()

    def close(self) -> None:
        '''Restore model head state if restricted by `active_heads`.'''
        if self._heads_restricted:
            self._heads_restricted = False
            self._model.reset_heads()

    def flush(self) -> list[StripPrediction]:
        '''
        Execute queued tiles, emit remaining strips, and reset heads.

        Returns:
            list[StripPrediction]:
                Final trailing prediction strip, if any rows remain.
        '''
        try:
            if self._pending:
                self._execute_pending()
            remaining = self._raster_height - self._buf_start
            if remaining > 0 and self._weight_buf is not None:
                return self._emit_rows(remaining)
            return []
        finally:
            self.close()

    # ----- private helpers
    def _execute_pending(self) -> None:
        '''Run model forward pass on queued tiles and blend outputs.'''
        batch = self._pending
        self._pending = []

        stacked = numpy.stack([tile.patch for tile in batch], axis=0)
        x_tensor = torch.as_tensor(
            stacked,
            dtype=torch.float32,
            device=self._device,
        )
        dev_type = torch.device(self._device).type
        amp_ctx = (
            torch.amp.autocast(device_type=dev_type, dtype=self._amp_dtype)
            if self._amp_dtype is not None
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            outputs = self._model(x_tensor, ids_domain=None, vec_domain=None)

        head_arrays = {
            head: tensor.detach().cpu().float().numpy()
            for head, tensor in outputs.items()
        }
        max_end = max(tile.row_off + tile.valid_h for tile in batch)
        needed_rows = max_end - self._buf_start
        self._ensure_capacity(needed_rows, head_arrays)
        self._accumulate_batch(batch, head_arrays)

    def _ensure_capacity(
        self,
        needed_rows: int,
        head_arrays: typing.Mapping[str, numpy.ndarray],
    ) -> None:
        '''Ensure rolling strip buffers hold at least `needed_rows`.'''
        width = self._raster_width
        if self._weight_buf is None or self._valid_buf is None:
            _validate_head_class_ranges(
                head_arrays,
                class_index_offset=self._class_index_offset,
                nodata_value=self._nodata_value,
            )
            self._weight_buf = numpy.zeros(
                (needed_rows, width),
                dtype=numpy.float32,
            )
            self._valid_buf = numpy.zeros((needed_rows, width), dtype=bool)
            self._logit_bufs = {
                head: numpy.zeros(
                    (arr.shape[1], needed_rows, width),
                    dtype=numpy.float32,
                )
                for head, arr in head_arrays.items()
            }
            return

        cur_rows = self._weight_buf.shape[0]
        if needed_rows <= cur_rows:
            return
        grow = needed_rows - cur_rows
        self._weight_buf = numpy.pad(self._weight_buf, ((0, grow), (0, 0)))
        self._valid_buf = numpy.pad(self._valid_buf, ((0, grow), (0, 0)))
        for head, buf in self._logit_bufs.items():
            self._logit_bufs[head] = numpy.pad(
                buf,
                ((0, 0), (0, grow), (0, 0)),
            )

    def _accumulate_batch(
        self,
        batch: list[_PendingTile],
        head_arrays: typing.Mapping[str, numpy.ndarray],
    ) -> None:
        '''Add weighted logits, weights, and masks into rolling buffers.'''
        assert self._weight_buf is not None and self._valid_buf is not None
        for idx, tile in enumerate(batch):
            r0 = tile.row_off - self._buf_start
            r1 = r0 + tile.valid_h
            c0 = tile.col_off
            c1 = c0 + tile.valid_w
            w_patch = self._blend[:tile.valid_h, :tile.valid_w]

            self._weight_buf[r0:r1, c0:c1] += w_patch
            self._valid_buf[r0:r1, c0:c1] |= tile.valid_mask
            for head, arr in head_arrays.items():
                logits = arr[idx, :, :tile.valid_h, :tile.valid_w]
                self._logit_bufs[head][:, r0:r1, c0:c1] += (
                    logits * w_patch[None, :, :]
                )

    def _emit_rows(self, n_rows: int) -> list[StripPrediction]:
        '''Finalize and shift out `n_rows` from rolling strip buffers.'''
        if n_rows <= 0 or self._weight_buf is None or self._valid_buf is None:
            return []
        emit_h = min(n_rows, self._weight_buf.shape[0])
        w_slice = self._weight_buf[:emit_h]
        v_slice = self._valid_buf[:emit_h] & (w_slice > 0.0)
        denom = numpy.maximum(w_slice, numpy.float32(1e-8))
        class_maps, conf_maps, ent_maps = self._collect_strip_maps(
            emit_h,
            v_slice,
            denom,
        )
        row_off = self._buf_start
        self._shift_buffers(emit_h)
        return [
            StripPrediction(
                row_off=row_off,
                height=emit_h,
                class_maps=class_maps,
                confidence_maps=conf_maps,
                entropy_maps=ent_maps,
            )
        ]

    def _collect_strip_maps(
        self,
        emit_h: int,
        v_slice: numpy.ndarray,
        denom: numpy.ndarray,
    ) -> tuple[
        dict[str, numpy.ndarray],
        dict[str, numpy.ndarray],
        dict[str, numpy.ndarray],
    ]:
        '''Finalize class, confidence, and entropy maps for each head.'''
        class_maps: dict[str, numpy.ndarray] = {}
        conf_maps: dict[str, numpy.ndarray] = {}
        ent_maps: dict[str, numpy.ndarray] = {}
        for head, buf in self._logit_bufs.items():
            avg = buf[:, :emit_h, :] / denom[None, :, :]
            cls_map, conf_map, ent_map = _finalize_head(
                avg,
                v_slice,
                class_index_offset=self._class_index_offset,
                nodata_value=self._nodata_value,
                export_confidence=self._export_confidence,
                export_entropy=self._export_entropy,
            )
            class_maps[head] = cls_map
            if conf_map is not None:
                conf_maps[head] = conf_map
            if ent_map is not None:
                ent_maps[head] = ent_map
        return class_maps, conf_maps, ent_maps

    def _shift_buffers(self, emit_h: int) -> None:
        '''Discard finalized rows and advance rolling buffer origin.'''
        assert self._weight_buf is not None and self._valid_buf is not None
        keep = self._weight_buf.shape[0] - emit_h
        if keep > 0:
            self._weight_buf[:keep] = self._weight_buf[emit_h:]
            self._valid_buf[:keep] = self._valid_buf[emit_h:]
            for buf in self._logit_bufs.values():
                buf[:, :keep, :] = buf[:, emit_h:, :]
        self._weight_buf[keep:] = 0.0
        self._valid_buf[keep:] = False
        for buf in self._logit_bufs.values():
            buf[:, keep:, :] = 0.0
        self._buf_start += emit_h


# ----- private helpers
def _validate_engine_params(
    *,
    raster_height: int,
    raster_width: int,
    batch_size: int,
    class_index_offset: int,
    nodata_value: int,
) -> None:
    '''Validate scalar constructor invariants for `TiledInferenceEngine`.'''
    if raster_height <= 0 or raster_width <= 0:
        raise ValueError(
            f'Raster dimensions must be positive, got '
            f'({raster_height}, {raster_width})'
        )
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}')
    if class_index_offset not in (0, 1):
        raise ValueError(
            f'class_index_offset must be 0 or 1, got {class_index_offset}'
        )
    if nodata_value < 0 or nodata_value > 255:
        raise ValueError(
            f'nodata_value must be in [0, 255], got {nodata_value}'
        )


def _validate_spatial_divisor(
    model: core.MultiheadModelLike,
    patch_size: int,
) -> None:
    '''Reject `patch_size` incompatible with `model.spatial_divisor`.'''
    divisor = getattr(model, 'spatial_divisor', None)
    if (
        isinstance(divisor, int)
        and divisor > 1
        and patch_size % divisor != 0
    ):
        raise ValueError(
            f'patch_size ({patch_size}) must be divisible by '
            f'model.spatial_divisor ({divisor})'
        )


def _validate_head_class_ranges(
    head_arrays: typing.Mapping[str, numpy.ndarray],
    *,
    class_index_offset: int,
    nodata_value: int,
) -> None:
    '''Reject class IDs exceeding uint8 or colliding with nodata.'''
    for head, arr in head_arrays.items():
        max_cls = int(arr.shape[1]) + class_index_offset - 1
        if max_cls > 255:
            raise ValueError(
                f'Head {head!r} class range [{class_index_offset}, '
                f'{max_cls}] exceeds uint8'
            )
        if class_index_offset <= nodata_value <= max_cls:
            raise ValueError(
                f'nodata_value ({nodata_value}) collides with head '
                f'{head!r} valid class IDs [{class_index_offset}, {max_cls}]'
            )


def _finalize_head(  # pylint: disable=too-many-arguments
    avg_logits: numpy.ndarray,
    valid_mask: numpy.ndarray,
    *,
    class_index_offset: int,
    nodata_value: int,
    export_confidence: bool,
    export_entropy: bool,
) -> tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None]:
    '''Convert blended logits to class IDs and optional uncertainty maps.'''
    pred = avg_logits.argmax(axis=0) + class_index_offset
    class_map = numpy.where(valid_mask, pred, nodata_value).astype(numpy.uint8)
    if not export_confidence and not export_entropy:
        return class_map, None, None

    shifted = avg_logits - avg_logits.max(axis=0, keepdims=True)
    exp_x = numpy.exp(shifted)
    probs = exp_x / numpy.maximum(exp_x.sum(axis=0, keepdims=True), 1e-12)

    conf_map: numpy.ndarray | None = None
    if export_confidence:
        conf_map = numpy.where(
            valid_mask,
            probs.max(axis=0),
            numpy.nan,
        ).astype(numpy.float32)

    ent_map: numpy.ndarray | None = None
    if export_entropy:
        num_classes = probs.shape[0]
        if num_classes > 1:
            raw_ent = -numpy.sum(
                probs * numpy.log(numpy.clip(probs, 1e-12, 1.0)),
                axis=0,
            ) / math.log(num_classes)
        else:
            raw_ent = numpy.zeros(valid_mask.shape, dtype=numpy.float32)
        ent_map = numpy.where(valid_mask, raw_ent, numpy.nan).astype(
            numpy.float32
        )

    return class_map, conf_map, ent_map
