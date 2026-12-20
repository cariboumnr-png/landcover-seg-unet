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

'''Top-level tiled geospatial inference configuration.'''

# standard imports
import dataclasses
# local imports
import landseg._constants as c
import landseg.configs.schema.base as base


# ----- public dataclasses
@dataclasses.dataclass
class InferenceConfig(base.BaseConfigSection):
    # pylint: disable=too-many-instance-attributes
    '''Configuration for tiled geospatial raster inference runs.'''
    device: str = 'auto'
    input_raster: str | None = None
    valid_mask: str | None = None
    band_order: list[str] | None = None
    model_source: str = 'auto'
    checkpoint: str | None = None
    baseline_entry_id: str | None = None
    mlflow_model_uri: str | None = None
    catalog_dpath: str | None = None
    patch_size: int = 256
    overlap: int = 64
    blend_mode: str = 'hann'
    batch_size: int = 16
    use_amp: bool = True
    heads: list[str] | None = None
    class_index_offset: int = 1
    export_confidence: bool = False
    export_entropy: bool = False
    export_preview: bool = False
    output_dpath: str | None = None
    compress: str = 'deflate'
    nodata_value: int = 255

    @property
    def resolved_model_source(self) -> str | None:
        '''
        Return effective model source identifier or `None` if unset.

        When `model_source` is `'auto'`, applies precedence
        `mlflow_model_uri > baseline_entry_id > checkpoint`.
        '''
        if self.model_source != 'auto':
            return self.model_source
        for attr, kind in (
            ('mlflow_model_uri', 'mlflow'),
            ('baseline_entry_id', 'baseline'),
            ('checkpoint', 'checkpoint'),
        ):
            val = getattr(self, attr)
            if isinstance(val, str) and val.strip():
                return kind
        return None

    def validate(self) -> None:
        '''Validate inference device, model source, tiling, and export.'''
        if not isinstance(self.device, str) or not self.device.strip():
            raise base.ConfigValidationError(
                'inference.device must be a non-empty string'
            )
        self.val.require_value_from(
            self.model_source,
            c.PREDICTION_MODEL_SOURCES,
            str,
        )
        self.val.require_value_from(
            self.blend_mode,
            c.PREDICTION_BLEND_MODES,
            str,
        )
        self.val.require_value_from(
            self.compress,
            c.PREDICTION_COMPRESS_MODES,
            str,
        )

        self.val.require_numeric_min(self.patch_size, 16, int)
        self.val.require_numeric_range(
            self.overlap,
            (0, self.patch_size - 1),
            int,
        )
        self.val.require_numeric_min(self.batch_size, 1, int)
        self.val.require_numeric_range(self.nodata_value, (0, 255), int)
        self.val.require_numeric_range(self.class_index_offset, (0, 1), int)

        self.val.require_types(self.use_amp, bool)
        self.val.require_types(self.export_confidence, bool)
        self.val.require_types(self.export_entropy, bool)
        self.val.require_types(self.export_preview, bool)

        _validate_optional_str_list(self.band_order, 'band_order')
        _validate_optional_str_list(self.heads, 'heads')


# ----- private helpers
def _validate_optional_str_list(
    values: list[str] | None,
    field_name: str,
) -> None:
    '''Validate an optional non-empty list of non-empty strings.'''
    if values is None:
        return
    if not isinstance(values, list) or not values:
        raise base.ConfigValidationError(
            f'inference.{field_name} must be a non-empty list'
        )
    if not all(isinstance(item, str) and item.strip() for item in values):
        raise base.ConfigValidationError(
            f'inference.{field_name} entries must be non-empty strings'
        )
