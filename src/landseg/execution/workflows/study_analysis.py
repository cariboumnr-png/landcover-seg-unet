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
Study-level trial analysis workflow.

Loads an Optuna study from storage, ranks completed trials according to
optimization direction, and persists a canonical `SweepSummary`
(`sweep_summary/v0.1.0`) under `ArtifactPaths.sweeps` (`AC-1`, `AC-6`).

Public APIs:
    - `execute_study_analysis`: Analyze study and persist `SweepSummary`.
'''

# standard imports
import pathlib
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.study as study


# ----- public functions
def execute_study_analysis(
    config: configs.RootConfig,
) -> dict[str, typing.Any]:
    '''
    Analyze completed sweep trials and persist canonical `SweepSummary`.

    Args:
        config:
            Root execution configuration containing `study.sweep`
            settings.

    Returns:
        dict[str, typing.Any]:
            Serialized `SweepSummary` envelope dictionary.
    '''
    sweep_paths = _resolve_analysis_sweep_paths(config)
    summary = study.analyze_study(config, sweep_paths=sweep_paths)
    return summary.as_dict


# ----- private helpers
def _resolve_analysis_sweep_paths(
    config: configs.RootConfig,
) -> artifacts.SweepPaths:
    '''Resolve canonical `SweepPaths` for post-hoc study analysis.'''
    art = artifacts.ArtifactPaths.from_config(config)
    try:
        return art.sweeps
    except ValueError:
        if config.session.output_dpath:
            return artifacts.SweepPaths.from_artifacts_dir(
                config.session.output_dpath
            )
        return artifacts.SweepPaths.from_artifacts_dir(
            pathlib.Path('./artifacts')
        )
