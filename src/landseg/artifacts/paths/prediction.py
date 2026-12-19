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
Canonical filesystem path handle for tiled raster prediction runs.

Public APIs:
    - `PREDICTION_RECORD_SCHEMA_ID`: Schema ID for prediction records.
    - `PredictionPaths`: Path manager for `run_XXXX` prediction outputs.
'''

# standard imports
import dataclasses
import pathlib
# local imports
import landseg.artifacts.paths.base as base

# ----- public constants
PREDICTION_RECORD_SCHEMA_ID: str = 'prediction_record/v0.1.0'


# ----- public dataclasses
@dataclasses.dataclass(frozen=True)
class PredictionPaths(base.RunScopedArtifactPaths):
    '''Path manager for run-scoped tiled raster prediction artifacts.'''

    @property
    def record(self) -> pathlib.Path:
        '''Return JSON filepath for the `prediction_record` envelope.'''
        return self.effective_run_folder / 'prediction_record.json'

    @property
    def log_file(self) -> pathlib.Path:
        '''Return log filepath for prediction execution logs.'''
        return self.effective_run_folder / 'predict.log'

    @property
    def previews(self) -> pathlib.Path:
        '''Return directory storing optional prediction preview plots.'''
        return self.effective_run_folder / 'previews'

    def class_map(self, head: str) -> pathlib.Path:
        '''
        Return GeoTIFF filepath for predicted class IDs of `head`.

        Args:
            head:
                Single-component prediction head identifier.

        Returns:
            pathlib.Path:
                Path to `<run_dir>/<head>_class.tif`.
        '''
        base.validate_path_token(head, label='prediction head')
        return self.effective_run_folder / f'{head}_class.tif'

    def confidence_map(self, head: str) -> pathlib.Path:
        '''
        Return GeoTIFF filepath for max-softmax confidence of `head`.

        Args:
            head:
                Single-component prediction head identifier.

        Returns:
            pathlib.Path:
                Path to `<run_dir>/<head>_confidence.tif`.
        '''
        base.validate_path_token(head, label='prediction head')
        return self.effective_run_folder / f'{head}_confidence.tif'

    def entropy_map(self, head: str) -> pathlib.Path:
        '''
        Return GeoTIFF filepath for normalized entropy of `head`.

        Args:
            head:
                Single-component prediction head identifier.

        Returns:
            pathlib.Path:
                Path to `<run_dir>/<head>_entropy.tif`.
        '''
        base.validate_path_token(head, label='prediction head')
        return self.effective_run_folder / f'{head}_entropy.tif'

    def preview_plot(self, head: str) -> pathlib.Path:
        '''
        Return PNG filepath for the optional preview plot of `head`.

        Args:
            head:
                Single-component prediction head identifier.

        Returns:
            pathlib.Path:
                Path to `<run_dir>/previews/<head>_preview.png`.
        '''
        base.validate_path_token(head, label='prediction head')
        return self.previews / f'{head}_preview.png'
