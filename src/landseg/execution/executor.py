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

'''Pipeline and workflow command execution dispatcher.'''

# pylint: disable=too-many-branches

# standard imports
import typing
# local imports
import landseg._constants as c
import landseg.configs as configs
import landseg.execution.pipelines as pipelines
import landseg.execution.preflight as preflight
import landseg.execution.workflows as workflows


# ----- public functions
def execute_command(root_config: configs.RootConfig) -> typing.Any:
    '''
    Run the selected CLI command with resolved configuration.

    Args:
        root_config:
            Resolved root execution configuration.

    Returns:
        typing.Any:
            Command output when applicable (e.g., pre-flight results or
            study sweep summary), or None otherwise.

    Raises:
        KeyError:
            If `root_config.command` is not a recognized command.
    '''
    command = root_config.command
    results = None

    match command:
        case 'preflight':
            results = preflight.run_preflight(root_config)

        case 'default':
            workflows.execute_default_action(root_config)

        case 'diagnose-overfit':
            workflows.execute_diagnose_overfit(root_config)

        case 'data-ingest':
            workflows.execute_batch_ingest(root_config)

        case 'e2e-intake':
            workflows.execute_e2e_intake(root_config)

        case 'e2e-experiment':
            workflows.execute_e2e_experiment(root_config)

        case 'study-analysis':
            results = workflows.execute_study_analysis(root_config)

        case 'study-baseline':
            results = workflows.execute_study_baseline(root_config)

        case 'study-sweep':
            results = workflows.execute_study_sweep(root_config)

        case 'world-grid':
            pipelines.WorldGridGeneration(root_config).run()

        case 'data-harmonize':
            pipelines.DataHarmonization(root_config).run()

        case 'data-prepare':
            pipelines.DataPreparation(root_config).run()

        case 'model-train':
            pipelines.ModelTraining(root_config).run()

        case 'model-evaluate':
            pipelines.ModelEvaluation(root_config).run()

        case 'model-predict':
            results = pipelines.ModelPrediction(root_config).run()

        case _:
            raise KeyError(f'Unknown command: {command}; allowed: {c.COMMANDS}')

    return results
