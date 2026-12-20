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

'''Boundary unit tests for `landseg.inference`.'''

# standard imports
import dataclasses
import typing
# third-party imports
import numpy
import pytest
import torch
# local imports
import landseg.core as core
import landseg.inference as inference


# ----- blend window tests
def test_build_blend_window_modes_and_validation():
    '''
    Given: Valid and invalid patch sizes, overlaps, and blend modes.
    When: Calling `build_blend_window`.
    Then: Return symmetric positive kernels and reject invalid arguments.
    '''
    flat = inference.build_blend_window(8, overlap=0, mode='hann')
    assert flat.dtype == numpy.float32 and flat.shape == (8, 8)
    numpy.testing.assert_array_equal(flat, numpy.ones((8, 8)))

    for mode in ('hann', 'cosine', 'center_crop'):
        win = inference.build_blend_window(16, overlap=4, mode=mode)
        assert win.dtype == numpy.float32 and win.shape == (16, 16)
        assert float(win.min()) >= float(numpy.float32(1e-4))
        numpy.testing.assert_allclose(win, win[::-1, :], atol=1e-6)
        numpy.testing.assert_allclose(win, win[:, ::-1], atol=1e-6)

    crop = inference.build_blend_window(16, overlap=4, mode='center_crop')
    assert float(crop[2, 2]) == 1.0
    assert float(crop[0, 0]) == pytest.approx(1e-4)

    with pytest.raises(ValueError, match='patch_size'):
        inference.build_blend_window(0, overlap=0)
    with pytest.raises(ValueError, match='overlap'):
        inference.build_blend_window(16, overlap=16)
    with pytest.raises(ValueError, match='blend mode'):
        inference.build_blend_window(16, overlap=4, mode='gaussian')


# ----- tiled inference engine tests
def test_tiled_inference_engine_batch_invariance_and_nodata():
    '''
    Given: A `28x24` synthetic tile stream and multi-head model stub.
    When: Running `TiledInferenceEngine` with `batch_size=1` and `4`.
    Then: Match predictions across batch sizes and mask invalid pixels.
    '''
    res_b1 = _run_stream(
        batch_size=1,
        class_index_offset=1,
        export_confidence=True,
        export_entropy=True,
    )
    res_b4 = _run_stream(
        batch_size=4,
        class_index_offset=1,
        export_confidence=True,
        export_entropy=True,
    )
    assert res_b1['emitted_before_flush'] >= 1

    cls_b1 = res_b1['class_maps']['species']
    cls_b4 = res_b4['class_maps']['species']
    conf = res_b1['confidence_maps']['species']
    ent = res_b1['entropy_maps']['species']

    numpy.testing.assert_array_equal(cls_b1, cls_b4)
    assert cls_b1.dtype == numpy.uint8 and cls_b1.shape == (28, 24)
    assert int(cls_b1[0, 0]) == 255
    assert numpy.isnan(conf[0, 0]) and numpy.isnan(ent[0, 0])

    valid = cls_b1 != 255
    assert set(numpy.unique(cls_b1[valid]).tolist()).issubset({1, 2, 3})
    assert bool(numpy.all((conf[valid] >= 0.0) & (conf[valid] <= 1.0)))
    assert bool(numpy.all((ent[valid] >= 0.0) & (ent[valid] <= 1.0)))

    zero_based = _run_stream(
        batch_size=2,
        class_index_offset=0,
        export_confidence=False,
        export_entropy=False,
    )
    cls_0 = zero_based['class_maps']['species']
    numpy.testing.assert_array_equal(cls_0[valid], cls_b1[valid] - 1)
    assert not zero_based['confidence_maps']
    assert not zero_based['entropy_maps']


def test_tiled_inference_engine_overlap_seam_smoothing_and_order_guard():
    '''
    Given: A position-biased stub across adjacent `16x16` tiles.
    When: Comparing `overlap=0` vs `overlap=8` (`hann`) and bad row order.
    Then: Smooth the seam discontinuity and reject decreasing `row_off`.
    '''
    def _seam_jump(overlap: int, blend_mode: str) -> float:
        engine = inference.TiledInferenceEngine(
            typing.cast(core.MultiheadModelLike, _PositionalBiasStub()),
            raster_height=16,
            raster_width=24,
            patch_size=16,
            overlap=overlap,
            blend_mode=blend_mode,
            batch_size=2,
            device='cpu',
            use_amp=False,
            export_confidence=True,
        )
        stride = 16 - overlap
        col_offs = [0, stride] if stride < 8 else [0, 8]
        strips: list[inference.StripPrediction] = []
        for col in col_offs:
            patch = numpy.zeros((1, 16, 16), dtype=numpy.float32)
            mask = numpy.ones((16, 16), dtype=bool)
            strips.extend(
                engine.submit_tile(
                    row_off=0,
                    col_off=col,
                    valid_h=16,
                    valid_w=16,
                    patch=patch,
                    valid_mask=mask,
                )
            )
        strips.extend(engine.flush())
        conf = numpy.concatenate(
            [s.confidence_maps['species'] for s in strips],
            axis=0,
        )
        return float(numpy.abs(numpy.diff(conf[8, :])).max())

    assert _seam_jump(8, 'hann') < _seam_jump(0, 'hann')

    guard_engine = inference.TiledInferenceEngine(
        typing.cast(core.MultiheadModelLike, _ConstantStub()),
        raster_height=32,
        raster_width=16,
        patch_size=16,
        overlap=0,
        batch_size=4,
        device='cpu',
        use_amp=False,
    )
    blank = numpy.zeros((1, 16, 16), dtype=numpy.float32)
    mask = numpy.ones((16, 16), dtype=bool)
    guard_engine.submit_tile(
        row_off=16,
        col_off=0,
        valid_h=16,
        valid_w=16,
        patch=blank,
        valid_mask=mask,
    )
    with pytest.raises(ValueError, match='non-decreasing row_off'):
        guard_engine.submit_tile(
            row_off=0,
            col_off=0,
            valid_h=16,
            valid_w=16,
            patch=blank,
            valid_mask=mask,
        )


def test_tiled_inference_engine_guards_and_context_cleanup():
    '''
    Given: Stubs with spatial divisor and head-reset tracking.
    When: Passing bad `patch_size`, colliding `nodata_value`, or aborting.
    Then: Reject invalid settings and restore head state on exit.
    '''
    stub = _TrackingStub()
    with pytest.raises(ValueError, match='spatial_divisor'):
        inference.TiledInferenceEngine(
            typing.cast(core.MultiheadModelLike, stub),
            raster_height=16,
            raster_width=16,
            patch_size=24,
            overlap=0,
            device='cpu',
            use_amp=False,
        )

    collision_engine = inference.TiledInferenceEngine(
        typing.cast(core.MultiheadModelLike, stub),
        raster_height=16,
        raster_width=16,
        patch_size=16,
        overlap=0,
        batch_size=1,
        device='cpu',
        use_amp=False,
        class_index_offset=0,
        nodata_value=0,
    )
    with pytest.raises(ValueError, match='collides with head'):
        collision_engine.submit_tile(
            row_off=0,
            col_off=0,
            valid_h=16,
            valid_w=16,
            patch=numpy.zeros((1, 16, 16), dtype=numpy.float32),
            valid_mask=numpy.ones((16, 16), dtype=bool),
        )

    with pytest.raises(RuntimeError, match='abort'):
        with inference.TiledInferenceEngine(
            typing.cast(core.MultiheadModelLike, stub),
            raster_height=16,
            raster_width=16,
            patch_size=16,
            overlap=0,
            device='cpu',
            use_amp=False,
            active_heads=['species'],
        ):
            raise RuntimeError('abort')
    assert stub.active_calls == [['species']]
    assert stub.reset_count == 1


def test_tiled_inferencer_streams_strips_tracks_count_and_closes_on_break():
    '''
    Given: A synthetic `28x24` tile stream and `build_inferencer`.
    When: Streaming full tiles, overriding device, and closing early.
    Then: Match engine outputs pixel-for-pixel, count tiles, and reset.
    '''
    expected = _run_stream(
        batch_size=2,
        class_index_offset=1,
        export_confidence=True,
        export_entropy=True,
    )
    cfg = _InferCfgStub(
        device='cpu',
        patch_size=16,
        overlap=4,
        blend_mode='hann',
        batch_size=2,
        use_amp=False,
        heads=None,
        class_index_offset=1,
        nodata_value=255,
        export_confidence=True,
        export_entropy=True,
    )
    tiles = [
        _TileStub(
            row_off=row_off,
            col_off=col_off,
            valid_h=16,
            valid_w=16,
            patch=numpy.full(
                (1, 16, 16),
                float(col_off) * 0.25,
                dtype=numpy.float32,
            ),
            valid_mask=(
                _corner_masked()
                if (row_off == 0 and col_off == 0)
                else numpy.ones((16, 16), dtype=bool)
            ),
        )
        for row_off in (0, 12)
        for col_off in (0, 8)
    ]

    inferencer = inference.build_inferencer(
        model=typing.cast(core.MultiheadModelLike, _ConstantStub()),
        config=cfg,
        raster_height=28,
        raster_width=24,
    )
    assert isinstance(inferencer, inference.TiledInferencer)
    strips = list(inferencer.run(tiles))
    assert inferencer.tile_count == len(tiles)
    cls_map = numpy.concatenate([s.class_maps['species'] for s in strips])
    conf_map = numpy.concatenate([s.confidence_maps['species'] for s in strips])
    ent_map = numpy.concatenate([s.entropy_maps['species'] for s in strips])
    numpy.testing.assert_array_equal(
        cls_map,
        expected['class_maps']['species'],
    )
    numpy.testing.assert_allclose(
        conf_map,
        expected['confidence_maps']['species'],
        equal_nan=True,
    )
    numpy.testing.assert_allclose(
        ent_map,
        expected['entropy_maps']['species'],
        equal_nan=True,
    )

    stub = _TrackingStub()
    cfg_override = dataclasses.replace(
        cfg,
        device='invalid',
        heads=['species'],
    )
    early = inference.build_inferencer(
        model=typing.cast(core.MultiheadModelLike, stub),
        config=cfg_override,
        raster_height=28,
        raster_width=24,
        device='cpu',
    )
    gen = early.run(tiles)
    _ = next(gen)
    gen.close()
    assert stub.active_calls == [['species']]
    assert stub.reset_count == 1


# ----- private helpers
@dataclasses.dataclass(frozen=True)
class _TileStub:
    '''Structural `TileWindowLike` stub for runner tests.'''
    row_off: int
    col_off: int
    valid_h: int
    valid_w: int
    patch: numpy.ndarray
    valid_mask: numpy.ndarray


@dataclasses.dataclass(frozen=True)
class _InferCfgStub:  # pylint: disable=too-many-instance-attributes
    '''Structural `InferenceConfigShape` stub for runner tests.'''
    device: str
    patch_size: int
    overlap: int
    blend_mode: str
    batch_size: int
    use_amp: bool
    heads: list[str] | None
    class_index_offset: int
    nodata_value: int
    export_confidence: bool
    export_entropy: bool
def _corner_masked() -> numpy.ndarray:
    '''Return a `16x16` validity mask with `(0, 0)` marked invalid.'''
    mask = numpy.ones((16, 16), dtype=bool)
    mask[0, 0] = False
    return mask
class _ConstantStub:
    '''Lightweight deterministic `MultiheadModelLike` stub.'''

    def __call__(
        self,
        x: torch.Tensor,
        *,
        ids_domain: torch.Tensor | None,
        vec_domain: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        del ids_domain, vec_domain
        bsz, _, height, width = x.shape
        out = torch.zeros(
            (bsz, 3, height, width),
            dtype=torch.float32,
            device=x.device,
        )
        out[:, 0] = x[:, 0]
        out[:, 1] = 0.5
        out[:, 2] = -0.5
        return {'species': out}

    def to(self, device: torch.device | str) -> typing.Self:
        '''No-op device move returning `self`.'''
        del device
        return self

    def eval(self) -> typing.Self:
        '''No-op eval mode switch returning `self`.'''
        return self

    def set_active_heads(self, active_heads: list[str] | None) -> None:
        '''No-op active heads setter.'''
        del active_heads

    def reset_heads(self) -> None:
        '''No-op head reset hook.'''


class _PositionalBiasStub(_ConstantStub):
    '''Stub emitting logits that ramp horizontally across each patch.'''

    def __call__(
        self,
        x: torch.Tensor,
        *,
        ids_domain: torch.Tensor | None,
        vec_domain: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        del ids_domain, vec_domain
        bsz, _, height, width = x.shape
        ramp = torch.linspace(-2.0, 2.0, width, device=x.device).view(
            1, 1, 1, width
        )
        out = torch.zeros(
            (bsz, 2, height, width),
            dtype=torch.float32,
            device=x.device,
        )
        out[:, 1:2] = ramp.expand(bsz, 1, height, width)
        return {'species': out}


class _TrackingStub(_ConstantStub):
    '''Stub recording `spatial_divisor`, `set_active_heads`, and resets.'''
    spatial_divisor = 16

    def __init__(self) -> None:
        self.active_calls: list[list[str] | None] = []
        self.reset_count = 0

    def set_active_heads(self, active_heads: list[str] | None) -> None:
        '''Record requested active heads.'''
        self.active_calls.append(active_heads)

    def reset_heads(self) -> None:
        '''Increment head-reset invocation counter.'''
        self.reset_count += 1


def _run_stream(
    *,
    batch_size: int,
    class_index_offset: int,
    export_confidence: bool,
    export_entropy: bool,
) -> dict[str, typing.Any]:
    '''Stream a `28x24` grid through `TiledInferenceEngine`.'''
    engine = inference.TiledInferenceEngine(
        typing.cast(core.MultiheadModelLike, _ConstantStub()),
        raster_height=28,
        raster_width=24,
        patch_size=16,
        overlap=4,
        blend_mode='hann',
        batch_size=batch_size,
        device='cpu',
        use_amp=False,
        class_index_offset=class_index_offset,
        nodata_value=255,
        export_confidence=export_confidence,
        export_entropy=export_entropy,
    )
    strips: list[inference.StripPrediction] = []
    for row_off in (0, 12):
        for col_off in (0, 8):
            patch = numpy.full(
                (1, 16, 16),
                float(col_off) * 0.25,
                dtype=numpy.float32,
            )
            mask = numpy.ones((16, 16), dtype=bool)
            if row_off == 0 and col_off == 0:
                mask[0, 0] = False
            strips.extend(
                engine.submit_tile(
                    row_off=row_off,
                    col_off=col_off,
                    valid_h=16,
                    valid_w=16,
                    patch=patch,
                    valid_mask=mask,
                )
            )
    emitted_before_flush = len(strips)
    strips.extend(engine.flush())

    class_maps = {
        head: numpy.concatenate([s.class_maps[head] for s in strips], axis=0)
        for head in strips[0].class_maps
    }
    conf_maps = {
        head: numpy.concatenate(
            [s.confidence_maps[head] for s in strips],
            axis=0,
        )
        for head in strips[0].confidence_maps
    }
    ent_maps = {
        head: numpy.concatenate([s.entropy_maps[head] for s in strips], axis=0)
        for head in strips[0].entropy_maps
    }
    return {
        'emitted_before_flush': emitted_before_flush,
        'class_maps': class_maps,
        'confidence_maps': conf_maps,
        'entropy_maps': ent_maps,
    }
