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

'''Model evaluation pipeline implementation.'''

# standard imports
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.core as core
import landseg.execution.pipelines.base as base
import landseg.geopipe as geopipe
import landseg.session as session
import landseg.visual as visual


# ----- public classes
class ModelEvaluation(base.SessionPipeline):
    '''Model evaluation pipeline.'''
    pipeline_name: str = 'model-evaluate'

    def run(self) -> float:
        '''
        Run model evaluation pipeline.

        Returns:
            float:
                Target evaluation metric value.

        Raises:
            Exception:
                If an error occurs during model evaluation.
        '''
        self._initialize_run()

        try:
            self.logger.log_sep()

            eval_config = self.config.session.evaluation
            runner = self.build_session_runner(
                mode_override='evaluate',
                eval_split=eval_config.valid_split,
            )
            if not eval_config.checkpoint:
                raise ValueError(
                    'session.evaluation.checkpoint must be set for evaluation.'
                )
            assert runner.evaluator is not None
            artifacts.load_checkpoint(
                model=runner.evaluator.model,
                fpath=eval_config.checkpoint,
                map_device=runner.evaluator.device,
            )
            runner.set_head_state()

            self.logger.set_inputs({
                'checkpoint': eval_config.checkpoint,
                'evaluation_split': eval_config.split
            })

            # evaluate
            results = runner.run_epoch(0) # will always run
            assert results.validation
            _metrics = results.validation.head_metrics
            metrics: dict[str, typing.Any] = {
                h: m.as_dict for h, m in _metrics.items()
            }
            mtl_metrics = _extract_mtl_metrics(results.validation)
            if mtl_metrics:
                metrics['mtl_metrics'] = mtl_metrics
            target_metrics = _compute_target_metrics(
                results,
                mtl_metrics=mtl_metrics,
                monitor_metric=(
                    self.config.session.orchestration.monitor.metric_name
                ),
                track_heads=(
                    self.config.session.orchestration.monitor.track_heads
                ),
            )
            if target_metrics:
                metrics['target_metrics'] = target_metrics

            # persist the validation log as the current outputs
            Ctrl = artifacts.Controller[dict]
            Ctrl(self.pipeline_paths.evaluation).persist(metrics)

            # update summary
            self.logger.set_status('SUCCESS')
            self.logger.set_results({'final': results.target_metrics})

            self._generate_evaluation_visuals(results, runner)

        except Exception as e:
            self.logger.set_status('FAILED')
            self.logger.error(f'Evaluation pipeline failed: {e}', exc_info=True)
            raise e

        finally:
            self.logger.log_sep()
            self.logger.close()

        return results.target_metrics

    def _generate_evaluation_visuals(
        self,
        results: core.SessionStepResults,
        runner: typing.Any,
    ) -> None:
        '''Plot confusion matrices and per-class evaluation metrics.'''
        if not results.validation or not results.validation.head_metrics:
            return

        self.pipeline_paths.plots.mkdir(parents=True, exist_ok=True)

        for head_name, h_metrics in results.validation.head_metrics.items():
            try:
                per_cls = (
                    getattr(h_metrics, 'class_iou', None) or
                    getattr(h_metrics, 'per_class_iou', None)
                )
                if per_cls is not None:
                    p_path = self.pipeline_paths.per_class_plot(head_name)
                    visual.plot_per_class_metrics(
                        per_cls,
                        metric_name='IoU',
                        title=f'Per-Class IoU - [{head_name}]',
                        save_path=p_path,
                        show=False,
                    )
                    self.logger.info(f'[OUTPUT] Saved per-class IoU plot to {p_path}')
            except (ValueError, TypeError, KeyError, RuntimeError, OSError) as err:
                self.logger.warning(
                    f'Could not plot per-class metrics for {head_name}: {err}'
                )

            try:
                cm_matrix = getattr(h_metrics, 'confusion_matrix', None)
                if cm_matrix is None and hasattr(runner, 'evaluator'):
                    cm_obj = getattr(runner.evaluator, 'metrics', {}).get(head_name, None)
                    cm_matrix = getattr(cm_obj, 'matrix', None)

                if cm_matrix is not None:
                    cm_path = self.pipeline_paths.confusion_matrix_plot(head_name)
                    visual.plot_confusion_matrix(
                        cm_matrix,
                        title=f'Confusion Matrix - [{head_name}]',
                        save_path=cm_path,
                        show=False,
                    )
                    self.logger.info(
                        f'[OUTPUT] Saved confusion matrix plot to {cm_path}'
                    )
            except (ValueError, TypeError, KeyError, RuntimeError, OSError) as err:
                self.logger.warning(
                    f'Could not plot confusion matrix for {head_name}: {err}'
                )

    def _create_logger(self) -> session.SessionLogger:
        '''Instantiate and configure the evaluation session logger.'''
        logger = session.SessionLogger(
            name=self.pipeline_name,
            log_file=self.pipeline_paths.report,
            console_lvl=self.console_level,
            enable_file_log=False,
        )
        logger.init_summary(
            run_id=self.pipeline_paths.run_id,
            command=self.config.command,
        )
        return logger

    def _build_context(self) -> core.DataSpecs:
        '''Build data specs and validate the evaluation split.'''
        dataspecs = geopipe.build_dataspec(
            self.artifact_paths.data_preparation,
            mode='default',
            ids_domain_name=self.config.data.specification.domain_ids_name,
            vec_domain_name=self.config.data.specification.domain_vec_name,
            knowledge_root=self.artifact_paths.knowledge_root,
        )

        eval_config = self.config.session.evaluation
        split_dict = getattr(dataspecs.splits, eval_config.split, None)
        if not split_dict:
            raise RuntimeError(
                f'Evaluation split "{eval_config.split}" has no blocks '
                'in prepared dataset.'
            )

        return dataspecs


# ----- private helpers
def _extract_mtl_metrics(validation: typing.Any) -> dict[str, float]:
    '''Extract finite float MTL metrics when validation provides a dict.'''
    raw_mtl = getattr(validation, 'mtl_metrics', None)
    if not isinstance(raw_mtl, dict):
        return {}
    return {str(k): float(v) for k, v in raw_mtl.items()}


def _compute_target_metrics(
    results: typing.Any,
    *,
    mtl_metrics: dict[str, float],
    monitor_metric: str,
    track_heads: dict[str, float] | None,
) -> dict[str, float]:
    '''Compute IoU and GEM target metrics on real step results.'''
    if not isinstance(results, core.SessionStepResults):
        return {}
    results.track('iou', track_heads)
    targets: dict[str, float] = {'iou': float(results.target_metrics)}
    if 'gem' in mtl_metrics:
        targets['gem'] = float(mtl_metrics['gem'])
    else:
        single_gem = _single_head_exact_match(results.validation)
        if single_gem is not None:
            targets['gem'] = single_gem
    results.track(monitor_metric, track_heads)
    return targets


def _single_head_exact_match(validation: typing.Any) -> float | None:
    '''Compute exact pixel match from a single head confusion matrix.'''
    head_metrics = getattr(validation, 'head_metrics', None)
    if not isinstance(head_metrics, dict) or len(head_metrics) != 1:
        return None
    only_head = next(iter(head_metrics.values()))
    cmatrix = getattr(only_head, 'cmatrix', None)
    if not isinstance(cmatrix, list) or not cmatrix:
        return None
    total = sum(int(cell) for row in cmatrix for cell in row)
    if total <= 0:
        return None
    hits = sum(
        int(cmatrix[idx][idx])
        for idx in range(len(cmatrix))
        if idx < len(cmatrix[idx])
    )
    return float(hits) / float(total)
