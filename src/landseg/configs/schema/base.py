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

'''Base class for a configuration section.'''

# standard imports
import collections.abc
import copy
import dataclasses
import typing
# local imports
import landseg.runtime.validator as val


# ----- typing aliases
ConfigValidationError = val.ValidationError


# ----- public classes
class BaseConfigSection:
    '''Base configuration class with shared validation primitives.'''

    val = val

    @property
    def as_dict(self) -> dict[str, typing.Any]:
        '''Return dictionary representation of the dataclass section.'''
        return dataclasses.asdict(typing.cast(typing.Any, self))

    def update_from_dict(
        self,
        mapping: collections.abc.Mapping[str, typing.Any],
    ) -> typing.Self:
        '''
        Update dataclass fields in place from a nested mapping.

        Args:
            mapping:
                Dictionary of field values keyed by attribute name.

        Returns:
            typing.Self:
                Updated configuration section instance.

        Raises:
            ConfigValidationError:
                If `mapping` is not a mapping instance.
        '''
        if not isinstance(mapping, collections.abc.Mapping):
            raise ConfigValidationError(
                'Configuration update payload must be a mapping'
            )
        _apply_mapping_to_dataclass(self, mapping)
        return self

    def validate(self) -> None:
        '''Validate section integrity with a default no-op.'''
        return None


# ----- private helpers
def _is_dataclass_instance(obj: object) -> bool:
    '''Return `True` when `obj` is a concrete dataclass instance.'''
    return dataclasses.is_dataclass(obj) and not isinstance(obj, type)


def _apply_mapping_to_dataclass(
    target: typing.Any,
    mapping: collections.abc.Mapping[str, typing.Any],
) -> None:
    '''Recursively populate `target` dataclass attributes from `mapping`.'''
    type_hints = typing.get_type_hints(type(target))
    for fld in dataclasses.fields(target):
        if fld.name not in mapping:
            continue
        raw_val = mapping[fld.name]
        cur_val = getattr(target, fld.name)
        hinted_type = type_hints.get(fld.name, fld.type)
        coerced = _coerce_value(cur_val, raw_val, hinted_type)
        setattr(target, fld.name, coerced)


def _coerce_value(
    cur_val: typing.Any,
    raw_val: typing.Any,
    hinted_type: typing.Any,
) -> typing.Any:
    '''Coerce `raw_val` to preserve nested config dataclasses and tuples.'''
    if _is_dataclass_instance(cur_val) and isinstance(
        raw_val, collections.abc.Mapping
    ):
        _apply_mapping_to_dataclass(cur_val, raw_val)
        return cur_val

    if isinstance(cur_val, dict) and isinstance(
        raw_val, collections.abc.Mapping
    ):
        if any(_is_dataclass_instance(v) for v in cur_val.values()):
            for key, item in raw_val.items():
                if (
                    key in cur_val
                    and _is_dataclass_instance(cur_val[key])
                    and isinstance(item, collections.abc.Mapping)
                ):
                    _apply_mapping_to_dataclass(cur_val[key], item)
                else:
                    cur_val[key] = copy.deepcopy(item)
            return cur_val
        return copy.deepcopy(dict(raw_val))

    item_cls = _resolve_dataclass_list_item_type(cur_val, hinted_type)
    if item_cls is not None and isinstance(raw_val, list):
        rebuilt: list[typing.Any] = []
        for item in raw_val:
            if isinstance(item, collections.abc.Mapping):
                inst = item_cls()
                _apply_mapping_to_dataclass(inst, item)
                rebuilt.append(inst)
            else:
                rebuilt.append(copy.deepcopy(item))
        return rebuilt

    if _expects_tuple(cur_val, hinted_type) and isinstance(
        raw_val, (list, tuple)
    ):
        return tuple(copy.deepcopy(x) for x in raw_val)

    return copy.deepcopy(raw_val)


def _resolve_dataclass_list_item_type(
    cur_val: typing.Any,
    hinted_type: typing.Any,
) -> type | None:
    '''Return element dataclass type when field represents a dataclass list.'''
    if isinstance(cur_val, list) and cur_val and _is_dataclass_instance(
        cur_val[0]
    ):
        return type(cur_val[0])
    if typing.get_origin(hinted_type) is list:
        args = typing.get_args(hinted_type)
        if args and isinstance(args[0], type) and dataclasses.is_dataclass(
            args[0]
        ):
            return args[0]
    return None


def _expects_tuple(cur_val: typing.Any, hinted_type: typing.Any) -> bool:
    '''Return `True` when the current value or type hint expects a tuple.'''
    if isinstance(cur_val, tuple):
        return True
    origin = typing.get_origin(hinted_type)
    if origin is tuple:
        return True
    for arg in typing.get_args(hinted_type):
        if arg is tuple or typing.get_origin(arg) is tuple:
            return True
    return False
