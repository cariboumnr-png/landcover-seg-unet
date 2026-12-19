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

'''Lazy synthetic GeoTIFF and isolated dummy dataset builders.'''

from __future__ import annotations

# standard imports
import pathlib
import typing

if typing.TYPE_CHECKING:
    import landseg.testing as testing


# ----- public builders
def make_geotiff_factory(
    tmp_path: pathlib.Path,
) -> typing.Callable[..., pathlib.Path]:
    '''
    Return a factory creating temporary tiny GeoTIFF files.

    Args:
        tmp_path:
            Temporary directory where GeoTIFFs will be written.

    Returns:
        typing.Callable[..., pathlib.Path]:
            Factory function returning the generated GeoTIFF path.
    '''
    def _create_dummy_geotiff(**kwargs: typing.Any) -> pathlib.Path:
        filename = kwargs.pop('filename', 'dummy.tif')
        file_path = tmp_path / filename
        _write_dummy_geotiff(file_path, **kwargs)
        return file_path

    return _create_dummy_geotiff


def ensure_session_dummy_data(
    tmp_path_factory: typing.Any,
) -> testing.PreHarmonizationDummyPaths:
    '''
    Generate isolated canonical dummy rasters in pytest temp space.

    Args:
        tmp_path_factory:
            Pytest session-scoped temporary directory factory.

    Returns:
        testing.PreHarmonizationDummyPaths:
            Paths to the isolated synthetic pre-harmonization dataset.
    '''
    # pylint: disable=import-outside-toplevel
    import landseg.testing as testing_mod

    in_dir = tmp_path_factory.mktemp('canonical_dummy_input')
    paths = testing_mod.PreHarmonizationDummyPaths(root=in_dir)
    if not paths.all_paths_exist:
        testing_mod.generate_pre_harmonization_data(in_dir)
    return paths


# ----- private helpers
def _write_dummy_geotiff(
    file_path: pathlib.Path,
    **kwargs: typing.Any,
) -> None:
    '''Write a synthetic GeoTIFF to `file_path` from keyword options.'''
    # pylint: disable=import-outside-toplevel
    import numpy
    import rasterio.transform
    import landseg.testing as testing_mod

    resolved_dtype = kwargs.get('dtype') or numpy.uint8
    tf = kwargs.get('transform') or rasterio.transform.from_origin(
        500000.0,
        6000000.0,
        20.0,
        20.0,
    )
    config = testing_mod.TIFFConfig(
        shape=(kwargs.get('height', 16), kwargs.get('width', 16)),
        bands=kwargs.get('bands', 3),
        crs=kwargs.get('crs', 'EPSG:3161'),
        transform=tf,
        dtype=resolved_dtype,
        nodata=kwargs.get('nodata', 0),
        descriptions=kwargs.get('descriptions'),
    )
    rng = numpy.random.default_rng(0)

    def _default_gen(shape, _):
        if numpy.issubdtype(resolved_dtype, numpy.floating):
            return rng.random(shape).astype(resolved_dtype)
        return rng.integers(0, 256, size=shape).astype(resolved_dtype)

    gen = kwargs.get('data_gen_func') or _default_gen
    testing_mod.create_dummy_geotiff(
        str(file_path),
        config=config,
        data_gen_func=gen,
    )
