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

'''Path manager for append-only baseline model catalog artifacts.'''

# standard imports
import dataclasses
import pathlib
import typing
# local imports
import landseg.artifacts.controller as controller


# ----- `CatalogPaths` definition
@dataclasses.dataclass(frozen=True)
class CatalogPaths:
    '''Path manager for baseline model catalog entries and index.'''
    root: pathlib.Path

    def __post_init__(self) -> None:
        object.__setattr__(self, 'root', pathlib.Path(self.root))

    @property
    def entries_dir(self) -> pathlib.Path:
        '''Return directory storing immutable catalog entry JSON files.'''
        return self.root / 'entries'

    @property
    def index(self) -> pathlib.Path:
        '''Return path to the catalog summary index JSON file.'''
        return self.root / 'index.json'

    def entry_fpath(self, entry_id: str) -> pathlib.Path:
        '''
        Return JSON filepath for `entry_id` under `entries_dir`.

        Args:
            entry_id:
                Single-component catalog entry identifier.

        Returns:
            pathlib.Path:
                Path to `{entry_id}.json` beneath `entries_dir`.

        Raises:
            controller.ArtifactError:
                If `entry_id` is empty or contains path separators.
        '''
        if (
            not isinstance(entry_id, str)
            or not entry_id.strip()
            or entry_id.startswith('_')
            or '/' in entry_id
            or '\\' in entry_id
            or '..' in entry_id
        ):
            raise controller.ArtifactError(
                f'Invalid catalog entry identifier: {entry_id!r}'
            )
        return self.entries_dir / f'{entry_id}.json'

    def list_entries(self) -> list[pathlib.Path]:
        '''Return sorted catalog entry JSON file paths on disk.'''
        if not self.entries_dir.is_dir():
            return []
        return [
            p
            for p in sorted(self.entries_dir.glob('*.json'))
            if not p.name.startswith('_')
        ]

    def init_folders(self) -> typing.Self:
        '''Create catalog root and entry storage directories if missing.'''
        self.root.mkdir(parents=True, exist_ok=True)
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        return self

    def validate(self) -> typing.Self:
        '''
        Validate that the catalog root directory exists on disk.

        Returns:
            typing.Self:
                Validated instance for method chaining.

        Raises:
            controller.ArtifactError:
                If the catalog root directory does not exist.
        '''
        if not self.root.is_dir():
            raise controller.ArtifactError(
                f'Catalog root directory does not exist: {self.root}'
            )
        return self
