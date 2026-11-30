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

'''Path manager for hyperparameter sweep summary and trial artifacts.'''

# standard imports
import dataclasses
import pathlib
import typing
# local imports
import landseg.artifacts.controller as controller


# ----- `SweepPaths` definition
@dataclasses.dataclass(frozen=True)
class SweepPaths:
    '''Path manager for persisted study sweep summaries and tables.'''
    root: pathlib.Path

    def __post_init__(self) -> None:
        object.__setattr__(self, 'root', pathlib.Path(self.root))

    @classmethod
    def from_artifacts_dir(
        cls,
        artifacts_dpath: str | pathlib.Path,
    ) -> typing.Self:
        '''
        Construct `SweepPaths` beneath a shared `artifacts/` directory.

        Args:
            artifacts_dpath:
                Parent artifacts directory path.

        Returns:
            typing.Self:
                `SweepPaths` rooted at `<artifacts_dpath>/sweeps`.
        '''
        return cls(pathlib.Path(artifacts_dpath) / 'sweeps')

    def study_dir(self, study_name: str) -> pathlib.Path:
        '''
        Return directory storing artifacts for `study_name`.

        Args:
            study_name:
                Single-component Optuna study identifier.

        Returns:
            pathlib.Path:
                Path to `<root>/<study_name>`.

        Raises:
            controller.ArtifactError:
                If `study_name` is empty, underscore-prefixed, or
                contains path traversal characters.
        '''
        _validate_study_name(study_name)
        return self.root / study_name

    def summary(self, study_name: str) -> pathlib.Path:
        '''
        Return JSON filepath for the versioned `SweepSummary` envelope.

        Args:
            study_name:
                Single-component Optuna study identifier.

        Returns:
            pathlib.Path:
                Path to `<root>/<study_name>/sweep_summary.json`.
        '''
        return self.study_dir(study_name) / 'sweep_summary.json'

    def trials_table(self, study_name: str) -> pathlib.Path:
        '''
        Return CSV filepath for exported Optuna study trials.

        Args:
            study_name:
                Single-component Optuna study identifier.

        Returns:
            pathlib.Path:
                Path to `<root>/<study_name>/trials.csv`.
        '''
        return self.study_dir(study_name) / 'trials.csv'

    def init_study_dir(self, study_name: str) -> pathlib.Path:
        '''
        Create and return `<root>/<study_name>` directory on disk.

        Args:
            study_name:
                Single-component Optuna study identifier.

        Returns:
            pathlib.Path:
                Created `<root>/<study_name>` directory path.
        '''
        dpath = self.study_dir(study_name)
        dpath.mkdir(parents=True, exist_ok=True)
        return dpath

    def init_folders(self) -> typing.Self:
        '''Create sweep root directory on disk if missing.'''
        self.root.mkdir(parents=True, exist_ok=True)
        return self

    def validate(self) -> typing.Self:
        '''
        Validate that the sweep root directory exists on disk.

        Returns:
            typing.Self:
                Validated instance for method chaining.

        Raises:
            controller.ArtifactError:
                If the sweep root directory does not exist.
        '''
        if not self.root.is_dir():
            raise controller.ArtifactError(
                f'Sweep root directory does not exist: {self.root}'
            )
        return self


# ----- private helpers
def _validate_study_name(study_name: str) -> None:
    '''Validate single-component non-blank `study_name` identifier.'''
    if not isinstance(study_name, str) or not study_name.strip():
        raise controller.ArtifactError(
            f'Invalid sweep study identifier: {study_name!r}'
        )
    if study_name.startswith('_') or any(
        sep in study_name for sep in ('/', '\\', '..')
    ):
        raise controller.ArtifactError(
            f'Invalid sweep study identifier: {study_name!r}'
        )
