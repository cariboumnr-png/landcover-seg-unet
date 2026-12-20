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
Scratch-staged tiled GeoTIFF strip writer for cloud-safe raster export.

Public APIs:
    - `TiledGeoTIFFWriter`: Context-managed tiled BigTIFF strip writer.
'''

# standard imports
import contextlib
import pathlib
import typing
# third-party imports
import numpy
import rasterio
import rasterio.io
import rasterio.windows
# local imports
import landseg._constants as c
import landseg.artifacts as artifacts
import landseg.geopipe.rasters._types as t

# ----- private constants
_COMPRESS_MODES = frozenset(c.PREDICTION_COMPRESS_MODES)


# ----- public classes
class TiledGeoTIFFWriter:
    # pylint: disable=too-many-instance-attributes
    '''Write single-band tiled GeoTIFF strips via local scratch staging.'''

    def __init__(  # pylint: disable=too-many-arguments
        self,
        output_path: str | pathlib.Path,
        *,
        width: int,
        height: int,
        crs: t.CRS | str | None,
        transform: t.Affine,
        dtype: str = 'uint8',
        nodata: float | int | None = 255,
        compress: str = 'deflate',
        block_size: int = 256,
        scratch_dir: str | pathlib.Path | None = None,
        tags: typing.Mapping[str, str] | None = None,
        band_description: str | None = None,
    ) -> None:
        '''
        Configure a tiled GeoTIFF writer backed by local scratch staging.

        Args:
            output_path:
                Final destination path for the published `.tif` file.
            width:
                Output raster width in pixels.
            height:
                Output raster height in pixels.
            crs:
                Output coordinate reference system.
            transform:
                Output affine transform matrix.
            dtype:
                Output rasterio pixel dtype string (default `'uint8'`).
            nodata:
                Output nodata value (default `255`).
            compress:
                Compression codec (`'deflate'`, `'lzw'`, or `'none'`).
            block_size:
                Internal GeoTIFF tile block size (multiple of 16).
            scratch_dir:
                Optional local scratch directory override.
            tags:
                Optional GDAL dataset-level metadata tags.
            band_description:
                Optional band 1 description label.

        Raises:
            ValueError:
                If dimensions, `block_size`, or `compress` are invalid.
        '''
        if width <= 0 or height <= 0:
            raise ValueError(
                f'Raster dimensions must be positive, got ({width}, {height})'
            )
        if block_size < 16 or block_size % 16 != 0:
            raise ValueError(
                f'block_size must be >= 16 and a multiple of 16, '
                f'got {block_size}'
            )
        compress_norm = compress.strip().lower()
        if compress_norm not in _COMPRESS_MODES:
            raise ValueError(
                f'Unsupported compress mode {compress!r}; '
                f'allowed: {sorted(_COMPRESS_MODES)}'
            )

        self._output_path = pathlib.Path(output_path)
        self._width = int(width)
        self._height = int(height)
        self._crs = crs
        self._transform = transform
        self._dtype = dtype
        self._nodata = nodata
        self._compress = compress_norm
        self._block_size = int(block_size)
        self._scratch_dir = scratch_dir
        self._tags = dict(tags) if tags else None
        self._band_description = band_description
        self._stack: contextlib.ExitStack | None = None
        self._dst: rasterio.io.DatasetWriter | None = None

    def __enter__(self) -> typing.Self:
        with contextlib.ExitStack() as stack:
            staging_path = stack.enter_context(
                artifacts.stage_to_scratch(
                    self._output_path,
                    scratch_dir=self._scratch_dir,
                )
            )
            profile: dict[str, typing.Any] = {
                'driver': 'GTiff',
                'width': self._width,
                'height': self._height,
                'count': 1,
                'dtype': self._dtype,
                'crs': self._crs,
                'transform': self._transform,
                'nodata': self._nodata,
                'tiled': True,
                'blockxsize': self._block_size,
                'blockysize': self._block_size,
                'BIGTIFF': 'IF_SAFER',
            }
            if self._compress != 'none':
                profile['compress'] = self._compress.upper()

            dst = stack.enter_context(
                rasterio.open(staging_path, 'w', **profile)
            )
            if self._tags:
                dst.update_tags(**self._tags)
            if self._band_description:
                dst.set_band_description(1, self._band_description)

            self._stack = stack.pop_all()
            self._dst = dst
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        stack = self._stack
        self._dst = None
        self._stack = None
        if stack is not None:
            stack.__exit__(exc_type, exc, tb)

    def write_strip(self, row_off: int, array: numpy.ndarray) -> None:
        '''
        Write a horizontal 2D strip `(strip_h, width)` to band 1.

        Args:
            row_off:
                Top row offset in pixels within the output raster.
            array:
                2D strip array matching output raster width.

        Raises:
            RuntimeError:
                If called outside an active context manager.
            ValueError:
                If strip shape or row bounds are invalid.
        '''
        if self._dst is None:
            raise RuntimeError(
                'TiledGeoTIFFWriter must be opened as a context manager.'
            )
        if array.ndim != 2:
            raise ValueError(
                f'Expected 2D strip array (H, W), got shape {array.shape}'
            )
        strip_h, strip_w = array.shape
        if strip_w != self._width:
            raise ValueError(
                f'Strip width {strip_w} does not match raster width '
                f'{self._width}'
            )
        if row_off < 0 or row_off + strip_h > self._height:
            raise ValueError(
                f'Strip rows [{row_off}, {row_off + strip_h}) exceed raster '
                f'height {self._height}'
            )
        win_cls: typing.Any = rasterio.windows.Window
        window = win_cls(0, row_off, strip_w, strip_h)
        self._dst.write(
            numpy.asarray(array, dtype=self._dtype),
            1,
            window=window,
        )
