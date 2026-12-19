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
Root entrypoint for all artifact path namespaces.

Each stage namespace resolves from its explicit directory root. The
legacy shared `root` is optional and used only as a fallback when a
stage root is not configured, so standalone decoupled execution never
requires a common experiment parent.

Public APIs:
    - `ArtifactPaths`: Aggregation facade over stage path namespaces.
'''

# standard imports
import dataclasses
import pathlib
import typing
# local imports
import landseg.artifacts.paths as paths
import landseg.configs as configs


# ----- private constants
_DEFAULT_STAGES: tuple[str, ...] = (
    'world_grid',
    'data_harmonization',
    'data_ingestion',
    'data_preparation',
    'session',
    'knowledge',
)
_KNOWN_STAGES: frozenset[str] = frozenset({
    *_DEFAULT_STAGES,
    'catalog',
    'predictions',
    'sweeps',
})


# ----- `ArtifactPaths` definition
@dataclasses.dataclass(frozen=True)
class ArtifactPaths:  # pylint: disable=too-many-instance-attributes
    '''Root entrypoint for all artifact path namespaces.'''
    root: pathlib.Path | None = None
    world_grid_root: pathlib.Path | None = None
    harmonization_root: pathlib.Path | None = None
    ingestion_root: pathlib.Path | None = None
    preparation_root: pathlib.Path | None = None
    session_root: pathlib.Path | None = None
    knowledge_root: pathlib.Path | None = None
    catalog_root: pathlib.Path | None = None
    predictions_root: pathlib.Path | None = None
    sweeps_root: pathlib.Path | None = None

    def __post_init__(self):
        for field_name in (
            'root',
            'world_grid_root',
            'harmonization_root',
            'ingestion_root',
            'preparation_root',
            'session_root',
            'knowledge_root',
            'catalog_root',
            'predictions_root',
            'sweeps_root',
        ):
            val = getattr(self, field_name)
            if val is not None:
                object.__setattr__(self, field_name, pathlib.Path(val))

    @classmethod
    def from_exp_root(cls, exp_root: str | pathlib.Path) -> typing.Self:
        '''
        Construct `ArtifactPaths` using the conventional experiment layout.

        Args:
            exp_root:
                Shared experiment root directory path.

        Returns:
            typing.Self:
                Resolved `ArtifactPaths` container rooted at `exp_root`.
        '''
        return cls(root=pathlib.Path(exp_root))

    @classmethod
    def from_config(cls, config: 'configs.RootConfig') -> typing.Self:
        '''
        Construct `ArtifactPaths` from a `RootConfig` instance.

        Args:
            config:
                Root configuration containing stage directory paths.

        Returns:
            typing.Self:
                Resolved `ArtifactPaths` container.
        '''
        exp_root = config.execution.exp_root
        catalog_dpath = (
            config.study.baseline.catalog_dpath
            or config.study.sweep.catalog_dpath
            or config.session.prediction.catalog_dpath
        )
        sweeps_dpath = (
            config.study.sweep.sweeps_dpath
            or config.study.baseline.sweeps_dpath
        )
        return cls(
            root=pathlib.Path(exp_root) if exp_root else None,
            world_grid_root=_to_path(config.data.world_grid.output_dpath),
            harmonization_root=_to_path(config.data.harmonization.output_dpath),
            ingestion_root=_to_path(config.data.ingestion.output_dpath),
            preparation_root=_to_path(config.data.preparation.output_dpath),
            session_root=_to_path(config.session.output_dpath),
            knowledge_root=_to_path(config.execution.knowledge_dir),
            catalog_root=_to_path(catalog_dpath),
            predictions_root=_to_path(config.session.prediction.output_dpath),
            sweeps_root=_to_path(sweeps_dpath),
        )

    @property
    def catalog(self) -> paths.CatalogPaths:
        '''Return path manager for baseline model catalog artifacts.'''
        r = _stage_root(
            self.catalog_root,
            self.root,
            pathlib.Path('artifacts') / 'catalog',
            'study.baseline.catalog_dpath',
        )
        return paths.CatalogPaths(r)

    @property
    def predictions(self) -> paths.PredictionPaths:
        '''Return path manager for tiled raster prediction artifacts.'''
        r = _stage_root(
            self.predictions_root,
            self.root,
            pathlib.Path('predictions'),
            'session.prediction.output_dpath',
        )
        return paths.PredictionPaths(root=r)

    @property
    def sweeps(self) -> paths.SweepPaths:
        '''Return path manager for study sweep summary artifacts.'''
        r = _stage_root(
            self.sweeps_root,
            self.root,
            pathlib.Path('artifacts') / 'sweeps',
            'study.sweep.sweeps_dpath',
        )
        return paths.SweepPaths(r)

    @property
    def world_grid(self) -> paths.WorldGridPaths:
        '''Return path manager for world grid artifacts.'''
        r = _stage_root(
            self.world_grid_root,
            self.root,
            pathlib.Path('artifacts') / 'world_grids',
            'data.world_grid.output_dpath',
        )
        return paths.WorldGridPaths(r)

    @property
    def data_harmonization(self) -> paths.HarmonizationPaths:
        '''Return path manager for harmonization artifacts.'''
        r = _stage_root(
            self.harmonization_root,
            self.root,
            pathlib.Path('artifacts') / 'harmonized_data',
            'data.harmonization.output_dpath',
        )
        return paths.HarmonizationPaths(r)

    @property
    def data_ingestion(self) -> paths.IngestionPaths:
        '''Return path manager for data ingestion artifacts.'''
        r = _stage_root(
            self.ingestion_root,
            self.root,
            pathlib.Path('artifacts') / 'ingested_data',
            'data.ingestion.output_dpath',
        )
        return paths.IngestionPaths(r)

    @property
    def data_preparation(self) -> paths.PreparationPaths:
        '''Return path manager for data preparation artifacts.'''
        r = _stage_root(
            self.preparation_root,
            self.root,
            pathlib.Path('artifacts') / 'prepared_data',
            'data.preparation.output_dpath',
        )
        return paths.PreparationPaths(r)

    @property
    def session(self) -> paths.SessionPaths:
        '''Return path manager for training session artifacts.'''
        r = _stage_root(
            self.session_root,
            self.root,
            pathlib.Path('results'),
            'session.output_dpath',
        )
        return paths.SessionPaths(root=r)

    @property
    def knowledge(self) -> paths.KnowledgePaths | None:
        '''Return path manager for knowledge artifacts, if set.'''
        if self.knowledge_root is None:
            return None
        return paths.KnowledgePaths(self.knowledge_root)

    def validate(
        self,
        stages: typing.Iterable[str] | None = None,
    ) -> typing.Self:
        '''
        Validate configured stage artifact paths.

        Args:
            stages:
                Optional iterable of stage attribute names to
                validate (e.g., `['world_grid', 'data_ingestion']`).
                If None, validates all stages whose roots are
                explicitly configured or derived.

        Returns:
            typing.Self:
                Validated instance for method chaining.

        Raises:
            ArtifactError:
                If any validated stage directory or file is missing.
            ValueError:
                If an unknown stage name is provided or an explicit
                stage has no configured root.
        '''
        target_stages = stages if stages is not None else _DEFAULT_STAGES
        for stage in target_stages:
            if stage not in _KNOWN_STAGES:
                raise ValueError(f'Unknown stage name: {stage}')
            try:
                stage_paths = getattr(self, stage)
                if stage_paths is not None:
                    stage_paths.validate()
            except ValueError:
                if stages is not None:
                    raise
                # Unconfigured stage is skipped when validating all defaults
                continue
        return self


# ----- private helpers
def _to_path(value: str | pathlib.Path | None) -> pathlib.Path | None:
    '''Normalize an optional configured path value.'''
    if value is None or value == '':
        return None
    return pathlib.Path(value)


def _stage_root(
    explicit: pathlib.Path | None,
    shared_root: pathlib.Path | None,
    fallback: pathlib.Path,
    config_key: str,
) -> pathlib.Path:
    '''
    Resolve one stage root.

    Explicit stage roots always win. The legacy shared root is only a
    fallback when provided; otherwise the caller must configure the
    stage path explicitly.
    '''
    if explicit is not None:
        return explicit
    if shared_root is not None:
        return shared_root / fallback
    raise ValueError(
        f'No root configured for this artifact namespace. Set '
        f'"{config_key}" explicitly, or provide a shared "root"/'
        f'"execution.exp_root" to derive it.'
    )
