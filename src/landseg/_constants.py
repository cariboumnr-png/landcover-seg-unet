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

'''Namespace for project environmental constants.'''

# standard imports
import pathlib


# ----- constants
PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent

TF_ISO8601: str = '%Y-%m-%dT%H:%M:%S'  # ISO-8601

OVERFIT_MAX_EPOCH: int = 1000

COMMANDS = [
    'default',
    'world-grid',
    'data-harmonize',
    'data-ingest',
    'data-prepare',
    'diagnose-overfit',
    'model-evaluate',
    'model-predict',
    'model-train',
    'e2e-intake',
    'e2e-experiment',
    'preflight',
    'study-analysis',
    'study-baseline',
    'study-sweep'
]

SECTION_RECIPES = [
    'world-grid',
    'data-harmonize',
    'data-ingest',
    'data-prepare',
    'diagnose-overfit',
    'model-evaluate',
    'model-predict',
    'model-train',
    'study-analysis',
    'study-baseline',
    'study-sweep'
]

E2E_RECIPES = [
    'e2e-intake',
    'e2e-experiment',
]

RECIPES = SECTION_RECIPES + E2E_RECIPES

SUPPORTED_STUDY_METRICS: tuple[str, ...] = (
    'iou',
    'gem',
)

COMPARISON_CLASSES: tuple[str, ...] = (
    'data_baseline',
    'framework_regression',
    'architecture_experiment',
    'tuning_experiment',
)

SWEEP_PRESETS: tuple[str, ...] = (
    'base',
    'optimizer',
    'throughput',
    'data_geometry',
    'context_window',
    'architecture',
    'bottleneck',
    'conditioning',
    'loss_major',
    'loss_auxiliary',
    'regularization',
    'head_weights',
    'mtl_joint',
    'hierarchy',
    'quick',
    'capacity',
    'mtl_quality',
    'production_candidate',
)

PREDICTION_MODEL_SOURCES: tuple[str, ...] = (
    'auto',
    'checkpoint',
    'baseline',
    'mlflow',
)
PREDICTION_BLEND_MODES: tuple[str, ...] = ('hann', 'cosine', 'center_crop')
PREDICTION_COMPRESS_MODES: tuple[str, ...] = ('deflate', 'lzw', 'none')
