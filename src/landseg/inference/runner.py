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
Generator-based runner and factory for strip-bounded tiled inference.

Public APIs:
    - `TiledInferencer`: Streaming runner over `TiledInferenceEngine`.
    - `build_inferencer`: Construct configured `TiledInferencer`.
'''

# standard imports
import collections.abc
# local imports
import landseg.core as core
import landseg.inference.protocols as protocols
import landseg.inference.tiled as tiled


# ----- public classes
class TiledInferencer:
    '''Streaming generator runner wrapping `TiledInferenceEngine`.'''

    def __init__(self, engine: tiled.TiledInferenceEngine) -> None:
        '''
        Initialize runner bound to a `TiledInferenceEngine` instance.

        Args:
            engine:
                Stateful strip-bounded tiled inference engine.
        '''
        self._engine = engine
        self._tile_count = 0

    @property
    def engine(self) -> tiled.TiledInferenceEngine:
        '''Return the underlying `TiledInferenceEngine` instance.'''
        return self._engine

    @property
    def tile_count(self) -> int:
        '''Return number of tiles processed during the last `run()`.'''
        return self._tile_count

    def run(
        self,
        tiles: collections.abc.Iterable[protocols.TileWindowLike],
    ) -> collections.abc.Generator[tiled.StripPrediction, None, None]:
        '''
        Stream normalized tiles through the engine and yield strips.

        Always flushes queued tiles and restores restricted model heads
        when iteration completes or exits early.

        Args:
            tiles:
                Iterable of normalized tile windows ordered by
                non-decreasing `row_off`.

        Yields:
            tiled.StripPrediction:
                Finalized horizontal prediction strips.
        '''
        self._tile_count = 0
        with self._engine:
            for tile in tiles:
                self._tile_count += 1
                yield from self._engine.submit_tile(
                    row_off=tile.row_off,
                    col_off=tile.col_off,
                    valid_h=tile.valid_h,
                    valid_w=tile.valid_w,
                    patch=tile.patch,
                    valid_mask=tile.valid_mask,
                )
            yield from self._engine.flush()


# ----- public functions
def build_inferencer(
    *,
    model: core.MultiheadModelLike,
    config: protocols.InferenceConfigShape,
    raster_height: int,
    raster_width: int,
    device: str | None = None,
) -> TiledInferencer:
    '''
    Build a configured `TiledInferencer` for one target raster.

    Args:
        model:
            Multi-head model conforming to `core.MultiheadModelLike`.
        config:
            Inference configuration supplying tiling and export options.
        raster_height:
            Full output raster height in pixels.
        raster_width:
            Full output raster width in pixels.
        device:
            Optional target execution device overriding `config.device`.

    Returns:
        TiledInferencer:
            Configured streaming tiled inference runner.
    '''
    target_device = config.device if device is None else device
    engine = tiled.TiledInferenceEngine(
        model,
        raster_height=raster_height,
        raster_width=raster_width,
        patch_size=config.patch_size,
        overlap=config.overlap,
        blend_mode=config.blend_mode,
        batch_size=config.batch_size,
        device=target_device,
        use_amp=config.use_amp,
        active_heads=config.heads,
        class_index_offset=config.class_index_offset,
        nodata_value=config.nodata_value,
        export_confidence=config.export_confidence,
        export_entropy=config.export_entropy,
    )
    return TiledInferencer(engine)
