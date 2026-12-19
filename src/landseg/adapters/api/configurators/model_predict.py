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

'''Geospatial tiled raster prediction configurator.'''

# standard imports
import pathlib
import typing
# local imports
import landseg.adapters.api.configurators as configurators


class ModelPredictConfigurator(configurators.BaseConfigurator):
    '''Configure a tiled geospatial raster inference run.'''

    def __init__(
        self,
        *,
        upstream_dpath: str | pathlib.Path | None = None,
        output_dpath: str | pathlib.Path | None = None,
        experiment_root: str | pathlib.Path | None = None,
        catalog_dpath: str | pathlib.Path | None = None,
    ) -> None:
        '''
        Initialize the tiled prediction configurator.

        Args:
            upstream_dpath:
                Optional prepared-data directory supplying schema stats.
            output_dpath:
                Optional destination root for prediction `run_XXXX`
                outputs.
            experiment_root:
                Optional experiment root directory for unified mode.
            catalog_dpath:
                Optional baseline catalog directory override.
        '''
        super().__init__(
            'model-predict',
            upstream_dpath=upstream_dpath,
            output_dpath=output_dpath,
            experiment_root=experiment_root,
        )
        if catalog_dpath is not None:
            self.cfg.session.prediction.catalog_dpath = str(catalog_dpath)

    def set_input(
        self,
        input_raster: str | pathlib.Path,
        *,
        valid_mask: str | pathlib.Path | None = None,
        band_order: list[str] | None = None,
    ) -> typing.Self:
        '''
        Configure input multi-band raster, mask, and band ordering.

        Args:
            input_raster:
                Path to the target multi-band GeoTIFF to score.
            valid_mask:
                Optional path to an aligned single-band validity mask.
            band_order:
                Optional explicit ordered band names overriding schema.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        pred = self.cfg.session.prediction
        pred.input_raster = str(input_raster)
        if valid_mask is not None:
            pred.valid_mask = str(valid_mask)
        if band_order is not None:
            pred.band_order = list(band_order)
        return self

    def set_model(  # pylint: disable=too-many-arguments
        self,
        *,
        model_source: str = 'auto',
        checkpoint: str | pathlib.Path | None = None,
        baseline_entry_id: str | None = None,
        mlflow_model_uri: str | None = None,
        catalog_dpath: str | pathlib.Path | None = None,
        device: str | None = None,
    ) -> typing.Self:
        '''
        Configure prediction model source, artifact locator, and device.

        Args:
            model_source:
                Resolution strategy (`'auto'`, `'checkpoint'`,
                `'baseline'`, or `'mlflow'`).
            checkpoint:
                Optional direct path to a `.pt` checkpoint file.
            baseline_entry_id:
                Optional baseline catalog entry ID.
            mlflow_model_uri:
                Optional MLflow / Unity Catalog model URI.
            catalog_dpath:
                Optional baseline catalog directory override.
            device:
                Optional execution device override (`'auto'`, `'cpu'`,
                `'cuda'`).

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        pred = self.cfg.session.prediction
        pred.model_source = model_source
        if checkpoint is not None:
            pred.checkpoint = str(checkpoint)
        if baseline_entry_id is not None:
            pred.baseline_entry_id = baseline_entry_id
        if mlflow_model_uri is not None:
            pred.mlflow_model_uri = mlflow_model_uri
        if catalog_dpath is not None:
            pred.catalog_dpath = str(catalog_dpath)
        if device is not None:
            self.set_device(device)
        return self

    def set_tiling(  # pylint: disable=too-many-arguments
        self,
        *,
        patch_size: int | None = None,
        overlap: int | None = None,
        blend_mode: str | None = None,
        batch_size: int | None = None,
        use_amp: bool | None = None,
    ) -> typing.Self:
        '''
        Configure sliding-window tiling, overlap blending, and batching.

        Args:
            patch_size:
                Optional square tile size in pixels (`>= 16`).
            overlap:
                Optional overlap between adjacent tiles in pixels.
            blend_mode:
                Optional blend kernel (`'hann'`, `'cosine'`, or
                `'center_crop'`).
            batch_size:
                Optional forward batch size (`>= 1`).
            use_amp:
                Optional flag enabling device-aware AMP autocast.

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        pred = self.cfg.session.prediction
        if patch_size is not None:
            pred.patch_size = patch_size
        if overlap is not None:
            pred.overlap = overlap
        if blend_mode is not None:
            pred.blend_mode = blend_mode
        if batch_size is not None:
            pred.batch_size = batch_size
        if use_amp is not None:
            pred.use_amp = bool(use_amp)
        return self

    def set_outputs(  # pylint: disable=too-many-arguments
        self,
        *,
        heads: list[str] | None = None,
        class_index_offset: int | None = None,
        export_confidence: bool | None = None,
        export_entropy: bool | None = None,
        export_preview: bool | None = None,
        compress: str | None = None,
        nodata_value: int | None = None,
    ) -> typing.Self:
        '''
        Configure prediction output heads, sidecars, and GeoTIFF format.

        Args:
            heads:
                Optional subset of head names to export.
            class_index_offset:
                Optional output class offset (`1` for 1-based, `0` for
                0-based).
            export_confidence:
                Optional flag exporting max-softmax confidence maps.
            export_entropy:
                Optional flag exporting normalized Shannon entropy maps.
            export_preview:
                Optional flag exporting downsampled preview PNG plots.
            compress:
                Optional GeoTIFF compression (`'deflate'`, `'lzw'`, or
                `'none'`).
            nodata_value:
                Optional `uint8` nodata fill value (`[0, 255]`).

        Returns:
            typing.Self:
                Configurator instance for method chaining.
        '''
        pred = self.cfg.session.prediction
        if heads is not None:
            pred.heads = list(heads)
        if class_index_offset is not None:
            pred.class_index_offset = class_index_offset
        if export_confidence is not None:
            pred.export_confidence = bool(export_confidence)
        if export_entropy is not None:
            pred.export_entropy = bool(export_entropy)
        if export_preview is not None:
            pred.export_preview = bool(export_preview)
        if compress is not None:
            pred.compress = compress
        if nodata_value is not None:
            pred.nodata_value = nodata_value
        return self
