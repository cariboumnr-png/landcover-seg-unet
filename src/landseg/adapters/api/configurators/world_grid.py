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

'''World grid canonical lifecycle configurator.'''

# standard imports
import pathlib
import typing
# local imports
import landseg.adapters.api.configurators as configurators


class WorldGridConfigurator(configurators.BaseConfigurator):
    '''Configure canonical world grid generation and persistence.'''

    def __init__(
        self,
        *,
        upstream_dpath: str | pathlib.Path | None = None,
        output_dpath: str | pathlib.Path | None = None,
        experiment_root: str | pathlib.Path | None = None,
    ):
        '''
        Initialize the world grid configurator.

        Args:
            upstream_dpath:
                Optional upstream directory path (unused for world
                grid).
            output_dpath:
                Optional destination directory for grid artifacts.
            experiment_root:
                Optional experiment root directory for unified mode.
        '''
        super().__init__(
            'world-grid',
            upstream_dpath=upstream_dpath,
            output_dpath=output_dpath,
            experiment_root=experiment_root,
        )

    def set_grid(  # pylint: disable=too-many-arguments
        self,
        tile_size: int = 256,
        tile_stride: int = 0,
        crs: str = '',
        mode: str = 'ref',
        reference_raster: str | pathlib.Path | None = None,
        *,
        export_geojson: bool = True,
    ) -> typing.Self:
        '''
        Set study extent and world grid tiling specifications.

        Args:
            tile_size:
                Square tile side length in pixels.
            tile_stride:
                Stride between adjacent tiles in pixels.
            crs:
                Target coordinate reference system string for manual
                grid mode.
            mode:
                Grid derivation mode (e.g., `'ref'` or `'manual'`).
            reference_raster:
                Optional reference raster path used when `mode` is
                `'ref'`.
            export_geojson:
                Whether to emit a companion GeoJSON polygon sidecar
                alongside the canonical grid JSON artifact.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        self.cfg.data.world_grid.mode = mode
        self.cfg.data.world_grid.manual_specs.crs_string = crs
        self.cfg.data.world_grid.tile_size = (tile_size, tile_size)
        self.cfg.data.world_grid.tile_stride = (tile_stride, tile_stride)
        self.cfg.data.world_grid.export_geojson = export_geojson
        if reference_raster:
            self.cfg.data.world_grid.ref_fpath = str(reference_raster)
        return self
