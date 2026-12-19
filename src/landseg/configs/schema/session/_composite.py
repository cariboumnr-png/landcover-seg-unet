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

'''Session configuration section.'''

# standard imports
import dataclasses
import typing
# local imports
import landseg.configs.schema.base as base
import landseg.configs.schema.session.dataloader as dataloader_sec
import landseg.configs.schema.session.engine as engine_sec
import landseg.configs.schema.session.evaluation as evaluation_sec
import landseg.configs.schema.session.orchestration as orchestration_sec
import landseg.configs.schema.session.prediction as prediction_sec

# ----- aliases
field = dataclasses.field
DataLoader = dataloader_sec.DataLoaderConfig
Engine = engine_sec.EngineConfig
Evaluation = evaluation_sec.EvaluationConfig
Orchestration = orchestration_sec.OrchestrationConfig
Prediction = prediction_sec.PredictionConfig


# ----- public types
SessionMode = typing.Literal['continuous', 'curriculum']
TrainingMode = typing.Literal['train', 'evaluate']


# ----- public dataclasses
@dataclasses.dataclass
class SessionConfig(base.BaseConfigSection):
    # pylint: disable=too-many-instance-attributes
    '''Composite configuration section for training and evaluation.'''
    dataloader: DataLoader = field(default_factory=DataLoader)
    engine: Engine = field(default_factory=Engine)
    orchestration: Orchestration = field(default_factory=Orchestration)
    evaluation: Evaluation = field(default_factory=Evaluation)
    prediction: Prediction = field(default_factory=Prediction)
    mode: str = 'continuous'
    output_dpath: str | None = None
    device: str = 'auto'
    seed: int | None = None
    deterministic: bool = False
    trackers: list[str] | None = None
    tracking_uri: str | None = None

    def __post_init__(self):
        if self.mode == 'curriculum':
            self.orchestration.monitor.allow_early_stop = False
        # allow_early_stop=True is invalid for curriculum

    @property
    def engine_exec(self) -> engine_sec.EngineExec:
        '''Return config subgroup: `session.EngineExec`.'''
        return self.engine.engine_exec

    @property
    def engine_optim(self) -> engine_sec.EngineOptim:
        '''Return config subgroup: `session.EngineOptim`.'''
        return self.engine.engine_optim

    @property
    def engine_schedule(self) -> engine_sec.EngineSchedule:
        '''Return config subgroup: `session.EngineSchedule`.'''
        return self.engine.engine_schedule

    @property
    def engine_tasks(self) -> engine_sec.EngineTask:
        '''Return config subgroup: `session.EngineTask`.'''
        return self.engine.engine_tasks

    @property
    def training_mode(self) -> SessionMode:
        '''Typed training mode.'''
        return typing.cast(SessionMode, self.mode)

    def validate(self, mode: str = 'train') -> None:
        '''
        Validate session sub-configurations for the active mode.

        Args:
            mode:
                Session validation mode (`'train'`, `'evaluate'`,
                `'baseline'`, or `'predict'`).

        Raises:
            base.ConfigValidationError:
                If `seed` or `deterministic` is invalid for the mode.
            ValueError:
                If `self.mode` conflicts with curriculum schema or is
                neither `'continuous'` nor `'curriculum'`.
        '''
        self.val.require_types(self.deterministic, bool)
        if mode == 'predict':
            if self.seed is not None:
                self.val.require_numeric_min(self.seed, 0, int)
            self.prediction.validate()
            return
        self.dataloader.validate()
        self.engine.validate()

        if mode in ('train', 'baseline'):
            if mode == 'train' and self.seed is None:
                raise base.ConfigValidationError(
                    'session.seed must be set to a non-negative '
                    'integer for training sessions'
                )
            if self.seed is not None:
                self.val.require_numeric_min(self.seed, 0, int)

            if self.mode == 'continuous':
                if self.orchestration.curriculum.schema != 'single':
                    raise ValueError(
                        '[curriculum.schema] must be "single" for a continuous '
                        'training session'
                    )
            elif self.mode == 'curriculum':
                if self.orchestration.curriculum.schema == 'single':
                    raise ValueError(
                        '[curriculum.schema] must not be "single" for a curriculum'
                        '-based training session; expected: "baseline" or "custom"'
                    )
            else:
                raise ValueError(
                    f'Invalid mode: {self.mode}, '
                    f'must be "continuous" or "curriculum"'
                )

            self.orchestration.validate()

        else:
            if self.seed is not None:
                self.val.require_numeric_min(self.seed, 0, int)
            self.evaluation.validate()
