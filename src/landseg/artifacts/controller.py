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
Artifact lifecycle controller.

Provides a generic controller for managing persisted artifacts with
lifecycle policies, integrity validation via SHA-256, and support for
JSON, NumPy, CSV, YAML, and PyTorch storage formats.

Public APIs:
    - `ArtifactError`: Base exception for artifact-related errors.
    - `Controller`: Generic controller for disk-based artifacts.
'''

# standard imports
from __future__ import annotations
import datetime
import hashlib
import json
import pathlib
import pickle
import typing
import zipfile
import zlib
# third-party imports
import numpy
import pandas
import torch
import yaml
# local imports
import landseg._constants as c
import landseg.artifacts as artifacts
import landseg.artifacts.storage.npzio as npzio

# ----- typing aliases
T = typing.TypeVar('T')


# ----- public classes
class Controller(typing.Generic[T]):
    '''
    Manage loading, validation, and persistence of disk-based artifacts.

    The controller enforces lifecycle policies, tracks file integrity
    via SHA256 hashing, and supports multiple serialization formats.
    '''

    def __init__(
        self,
        file_path: str | pathlib.Path,
        policy: artifacts.LifecyclePolicy | None = None,
        *,
        schema_id: str | None = None,
    ):
        '''
        Initialize the controller for a single artifact.

        Args:
            file_path:
                Absolute or relative path to the artifact file.
            policy:
                Lifecycle policy governing load and rebuild behavior.
                Defaults to `LOAD_OR_FAIL`.
            schema_id:
                Optional expected schema identifier for data integrity.

        Raises:
            _ArtifactMissing:
                If `file_path` is empty.
            ArtifactError:
                If the artifact file suffix is unsupported.
        '''
        if not bool(file_path):
            raise _ArtifactMissing

        path = pathlib.Path(file_path)
        self.fp = path
        self.dir = path.parent
        self.fname = path.name
        self.hash_fpath = path.parent / '_hash.json'
        self.type = self._get_file_type()
        self.policy = (
            policy if policy is not None
            else artifacts.LifecyclePolicy.LOAD_OR_FAIL
        )
        self.schema_id = schema_id

    @property
    def is_valid(self) -> bool:
        '''Return True if the artifact exists and its hash is valid.'''
        return pathlib.Path(self.fp).exists() and self._check_sha256()

    @property
    def sha256(self) -> str:
        '''Return SHA-256 hash value of the artifact file.'''
        return self.get_sha256(self.fp)

    @property
    def creation_time(self) -> str:
        '''Return formatted artifact file creation timestamp string.'''
        t = pathlib.Path(self.fp).stat().st_ctime
        return datetime.datetime.fromtimestamp(t).strftime(c.TF_ISO8601)

    # ----- public method
    @typing.overload
    def fetch(
        self,
        missing_ok: typing.Literal[False] = ...,
    ) -> T:...

    @typing.overload
    def fetch(
        self,
        missing_ok: typing.Literal[True],
    ) -> T | None:...

    @typing.overload
    def fetch(
        self,
        missing_ok: bool = ...,
    ) -> T | None:...

    def fetch(
        self,
        missing_ok: bool = False,
    ) -> T | None:
        '''
        Fetch the artifact according to the lifecycle policy.

        Args:
            missing_ok:
                If True, suppresses missing-artifact errors when policy
                is `LOAD_OR_FAIL` and returns None.

        Returns:
            T | None:
                Loaded artifact if valid and permitted by policy, or
                None to signal that reconstruction is required.

        Raises:
            ArtifactError:
                If the artifact is corrupted, fails integrity or
                `schema_id` validation, or is missing when `missing_ok`
                is False and policy is `LOAD_OR_FAIL`.
            NotImplementedError:
                If `self.policy` is not a supported lifecycle policy.
        '''
        data: T | None
        try:
            data = self._load()
        except _ArtifactMissing:
            data = None
        except ArtifactError as exc:
            raise ArtifactError from exc

        if data is not None and self.schema_id is not None:
            actual = data.get('schema_id') if isinstance(data, dict) else None
            if actual != self.schema_id:
                raise ArtifactError(
                    f"Schema mismatch in {self.fname}: "
                    f"expected '{self.schema_id}', got '{actual}'"
                )

        if data is None:
            if missing_ok:
                return None
            match self.policy:
                case artifacts.LifecyclePolicy.LOAD_OR_FAIL:
                    raise ArtifactError(
                        f'Required artifact is missing: {self.fname}'
                    )
                case artifacts.LifecyclePolicy.BUILD_IF_MISSING:
                    return None
                case artifacts.LifecyclePolicy.REBUILD:
                    return None
                case artifacts.LifecyclePolicy.LOAD_ONLY:
                    return None
                case _:
                    raise NotImplementedError(
                        f'Unsupported policy: {self.policy}'
                    )

        match self.policy:
            case (
                artifacts.LifecyclePolicy.LOAD_OR_FAIL
                | artifacts.LifecyclePolicy.BUILD_IF_MISSING
                | artifacts.LifecyclePolicy.LOAD_ONLY
            ):
                return data
            case artifacts.LifecyclePolicy.REBUILD:
                return None
            case _:
                raise NotImplementedError(f'Unsupported policy: {self.policy}')

    def persist(self, src: typing.Any):
        '''
        Persist an artifact to disk and update its hash record.

        Args:
            src:
                Serializable artifact object to be written.

        Raises:
            ArtifactError:
                If the input data has a mismatched `schema_id`.
            ValueError:
                If the input data is invalid for the chosen
                serialization format.
        '''
        if self.schema_id is not None and isinstance(src, dict):
            actual = src.get('schema_id')
            if actual != self.schema_id:
                raise ArtifactError(
                    f"Schema mismatch in {self.fname}: "
                    f"expected '{self.schema_id}', got '{actual}'"
                )

        # make sure parent directory exsits before writing
        if self.dir: # skip if write to root, e.g., ./file.json
            self.dir.mkdir(parents=True, exist_ok=True)

        # write files according to type and hash
        match self.type:
            case 'json':
                self._json_write(self.fp, src)
            case 'npz_dict':
                self._npz_write_dict(self.fp, src)
            case 'csv':
                self._csv_write(self.fp, src)
            case 'pt':
                self._pt_write(self.fp, src)
            case 'yaml':
                self._yaml_write(self.fp, src)
        self.hash()

    def hash(self, overwrite: bool = True):
        '''
        Create or update the hash record for the artifact.

        Args:
            overwrite:
                Whether to overwrite an existing hash entry for this
                artifact file.
        '''
        # create a new _hash.json if non exists
        try:
            records = self._json_read(self.hash_fpath)
        except (FileNotFoundError, json.JSONDecodeError):
            self._json_write(self.hash_fpath, {'root': self.dir})

        # read current records
        records = self._json_read(self.hash_fpath)
        # add hash record to json if not present or to overwrite
        if overwrite or self.fname not in records:
            records[self.fname] = self.sha256
            self._json_write(self.hash_fpath, records)

    @staticmethod
    def get_sha256(fp):
        '''
        Compute SHA-256 checksum of a file.

        Args:
            fp:
                Path to the target file to hash.

        Returns:
            str:
                Hexadecimal SHA-256 digest string.
        '''
        with open(fp, 'rb') as file:
            sha256 = hashlib.sha256()
            for chunk in iter(lambda: file.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    # ----- private method
    def _load(self) -> typing.Any:
        '''Load an artifact and verify its integrity.'''
        try:
            match self.type:
                case 'json': loaded = self._json_read(self.fp)
                case 'npz_dict': loaded = self._npz_read_dict(self.fp)
                case 'csv': loaded = self._csv_read(self.fp)
                case 'pt': loaded = self._pt_read(self.fp)
                case 'yaml': loaded = self._yaml_read(self.fp)
                case _: raise ValueError(f'Unsupported type: {self.type}')
            if self._check_sha256():
                return loaded
            raise _ArtifactHashMismatch
        except FileNotFoundError as exc:
            raise _ArtifactMissing from exc
        except (
            json.JSONDecodeError,
            yaml.YAMLError,
            zipfile.error,
            zlib.error,
            pandas.errors.ParserError,
            pandas.errors.EmptyDataError,
            pickle.UnpicklingError,
            EOFError,
            RuntimeError,
        ) as exc:
            raise _ArtifactCorrupted from exc

    def _check_sha256(self) -> bool:
        '''Check artifact hash against the recorded value.'''
        try:
            sha256_record = self._json_read(self.hash_fpath).get(self.fname)
            return self.sha256 == sha256_record
        except (FileNotFoundError, json.JSONDecodeError):
            return False

    def _get_file_type(self) -> str:
        '''Get file type by suffix.'''
        suffix = self.fp.suffix.lower()
        match suffix:
            case '.csv': return 'csv'
            case '.geojson' | '.json': return 'json'
            case '.npz': return 'npz_dict'
            case '.pt': return 'pt'
            case '.yaml' | '.yml': return 'yaml'
            case _: raise ArtifactError(f'Unsupported file type: {self.fp}')

    @staticmethod
    def _json_read(fp: pathlib.Path):
        '''Read JSON data from disk.'''
        with open(fp, 'r', encoding='UTF-8') as src:
            return json.load(src)

    @staticmethod
    def _json_write(fp: pathlib.Path, src: typing.Any):
        '''Write JSON data or formatted JSON string to disk.'''
        if isinstance(src, str): # special case: formatted JSON string
            with open(fp, 'w', encoding='UTF-8', newline='\n') as file:
                file.write(src)
        else:
            with open(fp, 'w', encoding='UTF-8', newline='\n') as file:
                json.dump(src, file, indent=4, default=str)

    @staticmethod
    def _csv_read(fp: pathlib.Path) -> pandas.DataFrame:
        '''Read CSV data from disk into DataFrame.'''
        return pandas.read_csv(fp)

    @staticmethod
    def _csv_write(fp: pathlib.Path, src: typing.Any) -> None:
        '''Write DataFrame or CSV formatted string to disk.'''
        if isinstance(src, pandas.DataFrame):
            src.to_csv(fp, lineterminator='\n')
        elif isinstance(src, str):
            with open(fp, 'w', encoding='UTF-8', newline='\n') as file:
                file.write(src)
        else:
            raise ValueError(f'Unsupported CSV source type: {type(src)}')

    @staticmethod
    def _pt_read(fp: pathlib.Path) -> typing.Any:
        '''Read PyTorch object or tensor from disk.'''
        return torch.load(fp, map_location='cpu', weights_only=True)

    @staticmethod
    def _pt_write(fp: pathlib.Path, src: typing.Any) -> None:
        '''Write PyTorch object or tensor to disk.'''
        torch.save(src, fp)

    @staticmethod
    def _npz_read_dict(fp: pathlib.Path):
        '''Load a dictionary of arrays from a compressed NPZ file.'''
        data = numpy.load(fp)
        keys = data['keys']
        if keys.ndim == 2:
            resolved_keys = [tuple(int(x) for x in k) for k in keys]
        else:
            resolved_keys = [k.item() if hasattr(k, 'item') else k for k in keys]
        return dict(zip(resolved_keys, data['values']))

    @staticmethod
    def _npz_write_dict(fp: pathlib.Path, src: typing.Any):
        '''Persist a dictionary of NumPy arrays as a compressed NPZ.'''
        # early exits
        if not src:
            raise ValueError('Cannot save empty dict')
        if not (
            isinstance(src, dict) and
            all(isinstance(v, numpy.ndarray) for v in src.values())
        ):
            raise ValueError('Input source must be a dictionary of arrays')

        # get keys and values
        keys_list = list(src.keys())
        values_list = list(src.values())

        # validate keys
        try:
            keys = numpy.array(keys_list)
        except Exception as e:
            raise TypeError('Keys cannot be converted to array') from e
        if keys.dtype == object:
            raise TypeError('Keys not stackable (ragged/inconsistent types/lens)')
        # validate values
        try:
            values = numpy.stack(values_list)
        except Exception as e:
            raise ValueError(f'Values are not stackable: {e}') from e

        # write src to npz
        npzio.savez_compressed(fp, keys=keys, values=values)

    @staticmethod
    def _yaml_read(fp: pathlib.Path) -> typing.Any:
        '''Read YAML data from disk.'''
        with open(fp, 'r', encoding='UTF-8') as src:
            return yaml.safe_load(src)

    @staticmethod
    def _yaml_write(fp: pathlib.Path, src: typing.Any) -> None:
        '''Write data to disk.'''
        class _Dumper(yaml.SafeDumper):
            '''YAML dumper supporting `PurePath` serialization.'''

        _Dumper.add_multi_representer(
            pathlib.PurePath,
            lambda dumper, data: dumper.represent_scalar(
                'tag:yaml.org,2002:str', str(data)
            ),
        )
        with open(fp, 'w', encoding='utf-8', newline='\n') as f:
            yaml.dump(src, f, Dumper=_Dumper, sort_keys=False)


class ArtifactError(Exception):
    '''Base class for artifact-related errors.'''

    def __init__(self, message='Error loading artifact'):
        '''
        Initialize `ArtifactError` with an error message.

        Args:
            message:
                Human-readable error description.
        '''
        super().__init__(message)


class _ArtifactCorrupted(ArtifactError):
    '''Error raised when an artifact file is corrupted.'''

    def __init__(self, message='Artifact file probably corrupted'):
        '''
        Initialize `_ArtifactCorrupted` with an error message.

        Args:
            message:
                Human-readable error description.
        '''
        super().__init__(message)


class _ArtifactHashMismatch(ArtifactError):
    '''Error raised when an artifact hash check fails.'''

    def __init__(self, message='Artifact file hash value mismatch'):
        '''
        Initialize `_ArtifactHashMismatch` with an error message.

        Args:
            message:
                Human-readable error description.
        '''
        super().__init__(message)


class _ArtifactMissing(ArtifactError):
    '''Error raised when a required artifact file is missing.'''

    def __init__(self, message='Artifact file not found on disk'):
        '''
        Initialize `_ArtifactMissing` with an error message.

        Args:
            message:
                Human-readable error description.
        '''
        super().__init__(message)
