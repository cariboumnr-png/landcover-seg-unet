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

'''Lazy configuration fixture builders for unit and contract tests.'''

from __future__ import annotations

# standard imports
import pathlib
import typing

if typing.TYPE_CHECKING:
    import landseg.configs as configs
    import landseg.configs.schema.models.backbones as backbones_schema
    import landseg.configs.schema.models.conditioners as conditioners_schema


# ----- public builders
def make_root_config(
    exp_root: pathlib.Path | None = None,
    command: str = 'default',
    seed: int | None = 42,
) -> configs.RootConfig:
    '''
    Build a minimal `RootConfig` instance for testing.

    Args:
        exp_root:
            Optional experiment root directory path.
        command:
            Execution command identifier.
        seed:
            Optional session RNG seed.

    Returns:
        configs.RootConfig:
            Configured `RootConfig` instance.
    '''
    # pylint: disable=import-outside-toplevel
    import landseg.configs as configs_mod

    root = configs_mod.RootConfig(command=command)
    if exp_root is not None:
        root.execution.exp_root = str(exp_root)
    if seed is not None:
        root.session.seed = seed
    return root


def make_unet_backbone_config(
    body_type: str = 'unet',
    base_ch: int = 4,
    bottleneck: typing.Literal['conv', 'hybrid', 'transformer'] = 'conv',
) -> backbones_schema.UNetBackboneConfig:
    '''
    Build a micro-sized `UNetBackboneConfig` for fast CPU tests.

    Args:
        body_type:
            Backbone body variant (`'unet'`, `'unetpp'`, or `'unetppp'`).
        base_ch:
            Base channel width for encoder/decoder blocks.
        bottleneck:
            Bottleneck variant (`'conv'`, `'hybrid'`, or `'transformer'`).

    Returns:
        backbones_schema.UNetBackboneConfig:
            Constructed backbone configuration.
    '''
    # pylint: disable=import-outside-toplevel
    import landseg.configs.schema.models.backbones as backbones_mod

    conv_params = backbones_mod.ConvParams(
        norm=None,
        gn_groups=None,
        p_drop=0.0,
    )
    transformer_params = backbones_mod.Transformer(
        num_heads=1,
        mlp_ratio=2.0,
        dropout=0.0,
        attn_dropout=0.0,
    )
    body_cfg = backbones_mod.UNetBodyConfig(
        body=body_type,
        base_ch=base_ch,
        encoder_conv_params=conv_params,
        nodes_conv_params=conv_params,
        decoder_conv_params=conv_params,
    )
    match bottleneck:
        case 'conv':
            n_conv, n_transformer = 1, None
        case 'hybrid':
            n_conv, n_transformer = 1, 1
        case 'transformer':
            n_conv, n_transformer = None, 1
    btnk_cfg = backbones_mod.BottleneckConfig(
        variant=bottleneck,
        num_conv_blocks=n_conv,
        conv_params=conv_params,
        num_transformer_blocks=n_transformer,
        transformer_params=transformer_params,
    )
    return backbones_mod.UNetBackboneConfig(
        body=body_cfg,
        bottleneck=btnk_cfg,
    )


def make_domain_target_config(
    *,
    name: str = 'test_target',
    use_ids: bool = False,
    use_vec: bool = False,
    ids_embd_dims: int = 4,
    vec_proj_dims: int = 4,
    vec_proj_config: conditioners_schema.ProjectionConfig | None = None,
    conditioner_config: conditioners_schema.ConditionerAdapter | None = None,
) -> conditioners_schema.DomainTargetConfig:
    '''
    Build a domain conditioning target configuration.

    Args:
        name:
            Conditioner target name (`'film'` or `'concat'`).
        use_ids:
            Whether discrete domain IDs are enabled.
        use_vec:
            Whether continuous domain vectors are enabled.
        ids_embd_dims:
            Embedding dimension when `use_ids` is enabled.
        vec_proj_dims:
            Projection dimension when `use_vec` is enabled.
        vec_proj_config:
            Optional vector projection adapter config.
        conditioner_config:
            Optional conditioner adapter config.

    Returns:
        conditioners_schema.DomainTargetConfig:
            Configured `FiLM` or `Concat` domain target schema.
    '''
    # pylint: disable=import-outside-toplevel,too-many-arguments
    import landseg.configs.schema.models.conditioners as cond_mod

    if (
        name == 'film'
        or (conditioner_config and 'hidden_dim' in conditioner_config)
    ):
        return cond_mod.FiLM(
            name=name,
            use_ids=use_ids,
            use_vec=use_vec,
            ids_embd_dims=ids_embd_dims if use_ids else 0,
            vec_proj_dims=vec_proj_dims if use_vec else 0,
            vec_proj_config=vec_proj_config or {'use_mlp': False},
            conditioner_config=conditioner_config or {'hidden_dim': 32},
        )
    return cond_mod.Concat(
        name=name,
        use_ids=use_ids,
        use_vec=use_vec,
        ids_embd_dims=ids_embd_dims if use_ids else 0,
        vec_proj_dims=vec_proj_dims if use_vec else 0,
        vec_proj_config=vec_proj_config or {'use_mlp': False},
        conditioner_config=conditioner_config or {},
    )
