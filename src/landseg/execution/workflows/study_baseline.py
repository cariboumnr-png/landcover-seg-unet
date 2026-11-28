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
Reproducible multi-seed baseline study workflow entrypoint.

Bridges `landseg.execution.pipelines` (`ModelTraining` and
`ModelEvaluation`) with `landseg.study.run_baseline`.

Public APIs:
    - `execute_study_baseline`: Run multi-seed baseline study.
'''

# standard imports
import pathlib
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.configs as configs
import landseg.execution.pipelines as pipelines
import landseg.study as study


# ----- public functions
def execute_study_baseline(
    config: configs.RootConfig,
    *,
    entry_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, typing.Any]:
    '''
    Execute a configured multi-seed baseline study and update catalog.

    Args:
        config:
            Root configuration specifying `study.baseline`, `session`,
            `models`, and prepared dataset locations.
        entry_id:
            Optional explicit catalog entry identifier.
        created_at:
            Optional ISO-8601 timestamp override for catalog entries.

    Returns:
        dict[str, typing.Any]:
            Serialized `BaselineCatalogEntry` summary dictionary.
    '''
    entry = study.run_baseline(
        config,
        _run_seed_training,
        _evaluate_test_checkpoint,
        entry_id=entry_id,
        created_at=created_at,
    )
    return entry.as_dict


# ----- private helpers
def _run_seed_training(seed_cfg: configs.RootConfig) -> artifacts.SessionPaths:
    '''Allocate a bound session run and execute ModelTraining.'''
    artifact_paths = artifacts.ArtifactPaths.from_config(seed_cfg)
    session_paths = artifacts.SessionPaths.allocate_run(
        artifact_paths.session.root
    )
    pipelines.ModelTraining(
        seed_cfg,
        artifact_paths=artifact_paths,
        pipeline_paths=session_paths,
    ).run()
    return session_paths


def _evaluate_test_checkpoint(
    eval_cfg: configs.RootConfig,
    checkpoint_fpath: pathlib.Path,
) -> dict[str, float]:
    '''Evaluate checkpoint on `'test'` split and extract metrics.'''
    eval_cfg.command = 'model-evaluate'
    eval_cfg.session.evaluation.checkpoint = str(checkpoint_fpath)
    eval_cfg.session.evaluation.split = 'test'

    artifact_paths = artifacts.ArtifactPaths.from_config(eval_cfg)
    eval_paths = artifacts.SessionPaths.allocate_run(
        artifact_paths.session.root
    )
    pipelines.ModelEvaluation(
        eval_cfg,
        artifact_paths=artifact_paths,
        pipeline_paths=eval_paths,
    ).run()

    payload = artifacts.Controller[dict[str, typing.Any]](
        eval_paths.evaluation
    ).fetch()
    return _extract_eval_metrics(
        payload,
        eval_cfg.study.baseline.evaluation_metrics,
    )


def _extract_eval_metrics(
    payload: typing.Any,
    evaluation_metrics: typing.Sequence[str],
) -> dict[str, float]:
    '''Extract requested scalar test metrics from `evaluation.json`.'''
    if not isinstance(payload, dict):
        raise artifacts.ArtifactError(
            'Expected dictionary payload in evaluation.json'
        )
    target = payload.get('target_metrics')
    mtl = payload.get('mtl_metrics')
    target_map = target if isinstance(target, dict) else {}
    mtl_map = mtl if isinstance(mtl, dict) else {}

    extracted: dict[str, float] = {}
    for metric_name in evaluation_metrics:
        if metric_name in target_map:
            extracted[metric_name] = float(target_map[metric_name])
        elif metric_name in mtl_map:
            extracted[metric_name] = float(mtl_map[metric_name])
        else:
            raise artifacts.ArtifactError(
                f'Evaluation output missing requested metric {metric_name!r}; '
                f'available target={sorted(target_map.keys())}, '
                f'mtl={sorted(mtl_map.keys())}'
            )
    return extracted
