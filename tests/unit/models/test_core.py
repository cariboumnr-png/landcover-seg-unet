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

'''Boundary unit tests for `landseg.models.core`.'''

# standard imports
import types
# third-party imports
import pytest
import torch
# local imports
import landseg.models.core as models_core
import tests.fixtures.configs as fixture_configs


# ----- `ConcatAdapter` contracts
def test_concat_adapter_forward_and_validation_errors():
    '''
    Given: `ConcatAdapter` with zero or positive concatenation channels.
    When: Forwarding with `None`, empty, single, combined, or invalid
        `DomainTargetPayload` inputs.
    Then: Return unchanged or channel-concatenated tensors and reject bad
        payloads with `ValueError`.
    '''
    x = torch.randn(2, 4, 8, 8)
    pass_adapter = models_core.ConcatAdapter(concat_dim=0)
    assert torch.allclose(pass_adapter(x, None), x)

    adapter = models_core.ConcatAdapter(concat_dim=8)
    with pytest.raises(ValueError, match='Expected DomainTargetPayload'):
        adapter(x, None)

    empty = models_core.DomainTargetPayload(ids_embd=None, vec_proj=None)
    with pytest.raises(ValueError, match='neither ids_embd nor vec_proj'):
        adapter(x, empty)

    ids = torch.randn(2, 8)
    vec = torch.randn(2, 8)
    out_ids = adapter(x, models_core.DomainTargetPayload(ids_embd=ids, vec_proj=None))
    assert out_ids.shape == (2, 12, 8, 8)
    assert torch.allclose(out_ids[:, 4:], ids.view(2, 8, 1, 1).expand(2, 8, 8, 8))

    out_vec = adapter(x, models_core.DomainTargetPayload(ids_embd=None, vec_proj=vec))
    assert torch.allclose(out_vec[:, 4:], vec.view(2, 8, 1, 1).expand(2, 8, 8, 8))

    out_both = adapter(x, models_core.DomainTargetPayload(ids_embd=ids, vec_proj=vec))
    assert torch.allclose(
        out_both[:, 4:],
        (ids + vec).view(2, 8, 1, 1).expand(2, 8, 8, 8),
    )

    with pytest.raises(ValueError, match='Mismatched payload dimensions'):
        adapter(
            x,
            models_core.DomainTargetPayload(ids_embd=ids, vec_proj=torch.randn(2, 6)),
        )
    with pytest.raises(ValueError, match='Expected domain dim=8, got 6'):
        adapter(
            x,
            models_core.DomainTargetPayload(ids_embd=torch.randn(2, 6), vec_proj=None),
        )


# ----- `FilmConditioner` contracts
def test_film_conditioner_lifecycle_errors_and_modulation():
    '''
    Given: `FilmConditioner` instances with pass-through and affine MLP
        configurations.
    When: Inspecting layers and running forward passes across valid and
        mismatched payloads.
    Then: Initialize MLP dimensions cleanly, guard payload errors, and
        apply `x * (1 + gamma) + beta` modulation.
    '''
    x_pass = torch.randn(2, 16, 4, 4)
    pass_cond = models_core.FilmConditioner(embed_dim=0, bottleneck_ch=16)
    assert pass_cond.film is None
    assert torch.allclose(pass_cond(x_pass, None), x_pass)

    cond = models_core.FilmConditioner(embed_dim=8, bottleneck_ch=4, hidden_dim=4)
    assert cond.embed_dim == 8
    assert cond.film is not None
    assert len(cond.film) == 3
    assert isinstance(cond.film[0], torch.nn.Linear)
    assert cond.film[0].out_features == 4
    assert isinstance(cond.film[2], torch.nn.Linear)
    assert cond.film[2].out_features == 8

    x = torch.ones(2, 4, 4, 4)
    assert torch.allclose(cond(x, None), x)
    assert torch.allclose(
        cond(x, models_core.DomainTargetPayload(ids_embd=None, vec_proj=None)),
        x,
    )

    with pytest.raises(ValueError, match='Mismatched payload dimensions'):
        cond(
            x,
            models_core.DomainTargetPayload(
                ids_embd=torch.randn(2, 8),
                vec_proj=torch.randn(2, 6),
            ),
        )
    with pytest.raises(ValueError, match='Expected embedding dim=8, got 6'):
        cond(
            x,
            models_core.DomainTargetPayload(
                ids_embd=torch.randn(2, 6),
                vec_proj=None,
            ),
        )

    class _FixedFilm(torch.nn.Module):
        '''Deterministic gamma=0.5, beta=0.2 affine sequence.'''

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            '''Emit constant gamma and beta parameters.'''
            return torch.cat(
                [torch.full((z.shape[0], 4), 0.5), torch.full((z.shape[0], 4), 0.2)],
                dim=1,
            )

    cond.film = _FixedFilm()  # type: ignore[assignment]
    modulated = cond(
        x,
        models_core.DomainTargetPayload(ids_embd=torch.randn(2, 8), vec_proj=None),
    )
    assert modulated.shape == (2, 4, 4, 4)
    assert torch.allclose(modulated, torch.full((2, 4, 4, 4), 1.7))


# ----- `DomainContextRouter` contracts
def test_domain_context_router_projections_and_forward():
    '''
    Given: Linear, MLP, and invalid `DomainTargetConfig` target maps.
    When: Constructing and forwarding through `DomainContextRouter`.
    Then: Build expected embedding/projection modules, reject invalid
        activations, and route populated or `None` inputs cleanly.
    '''
    t_ids = fixture_configs.make_domain_target_config(use_ids=True, ids_embd_dims=8)
    t_mlp = types.SimpleNamespace(
        use_ids=False,
        ids_embd_dims=0,
        use_vec=True,
        vec_proj_dims=8,
        vec_proj_config={
            'use_mlp': True,
            'hidden_dim': 16,
            'num_hidden_layers': 2,
            'dropout': 0.1,
            'activation': 'relu',
        },
    )

    router = models_core.DomainContextRouter(
        domain_ids_num=10,
        domain_vec_dim=5,
        targets={'target_ids': t_ids, 'target_mlp': t_mlp},  # type: ignore[dict-item]
    )
    assert isinstance(router.ids_embd['target_ids'], torch.nn.Embedding)
    assert router.ids_embd['target_ids'].embedding_dim == 8
    proj = router.vec_proj['target_mlp']
    assert isinstance(proj, torch.nn.Sequential)
    assert len(proj) == 7

    routed = router(torch.randint(0, 10, (2,)), torch.randn(2, 5))
    assert routed['target_ids'].ids_embd is not None
    assert routed['target_ids'].ids_embd.shape == (2, 8)
    assert routed['target_ids'].vec_proj is None
    assert routed['target_mlp'].vec_proj is not None
    assert routed['target_mlp'].vec_proj.shape == (2, 8)
    assert routed['target_mlp'].ids_embd is None

    routed_none = router(None, None)
    assert routed_none['target_ids'].ids_embd is None
    assert routed_none['target_mlp'].vec_proj is None

    t_bad = types.SimpleNamespace(
        use_ids=False,
        ids_embd_dims=0,
        use_vec=True,
        vec_proj_dims=8,
        vec_proj_config={'use_mlp': True, 'activation': 'invalid'},
    )
    with pytest.raises(ValueError, match='Unsupported activation: invalid'):
        models_core.DomainContextRouter(
            domain_ids_num=4,
            domain_vec_dim=5,
            targets={'bad': t_bad},  # type: ignore[dict-item]
        )


# ----- `HeadManager` contracts
def test_head_manager_routing_freezing_logit_adjust_and_nan_guards():
    '''
    Given: A `HeadManager` configured with two multi-class heads.
    When: Selecting active heads, freezing/unfreezing parameters, scaling
        logit adjustment, and detecting NaN/Inf logits.
    Then: Enforce gradient states, scale priors accurately via `forward`,
        raise `FloatingPointError` on NaN, and clamp Infs.
    '''
    hm = models_core.HeadManager(8, {'head_a': 2, 'head_b': 3})
    assert set(hm.active or ()) == {'head_a', 'head_b'}
    assert hm.frozen is None

    x = torch.randn(2, 8, 8, 8)
    all_out = hm(x, active_heads=None, logit_adjust={}, logit_adjust_alpha=1.0)
    assert all_out['head_a'].shape == (2, 2, 8, 8)
    assert all_out['head_b'].shape == (2, 3, 8, 8)

    subset = hm(x, active_heads=['head_a'], logit_adjust={}, logit_adjust_alpha=1.0)
    assert set(subset) == {'head_a'}
    assert subset['head_a'].shape == (2, 2, 8, 8)

    hm.freeze(['head_a', 'head_b'])
    assert all(not p.requires_grad for p in hm.outc['head_a'].parameters())
    hm.unfreeze(['head_a'])
    assert all(p.requires_grad for p in hm.outc['head_a'].parameters())
    assert all(not p.requires_grad for p in hm.outc['head_b'].parameters())
    hm.unfreeze()
    assert all(p.requires_grad for p in hm.outc['head_b'].parameters())

    conv_a = hm.outc['head_a']
    assert isinstance(conv_a, torch.nn.Conv2d) and conv_a.bias is not None
    with torch.no_grad():
        conv_a.weight.zero_()
        conv_a.bias.zero_()
    prior = torch.tensor([0.5, -0.5]).view(1, 2, 1, 1)
    x_ones = torch.ones(1, 8, 4, 4)

    for alpha in (1.0, 2.0, 0.0):
        adj = hm(
            x_ones,
            active_heads=['head_a', 'head_b'],
            logit_adjust={'head_a': prior},
            logit_adjust_alpha=alpha,
        )
        assert torch.allclose(adj['head_a'], (alpha * prior).expand(1, 2, 4, 4))

    with torch.no_grad():
        conv_a.bias.fill_(float('nan'))
    with pytest.raises(FloatingPointError, match='NaN detected'):
        hm(x_ones, active_heads=['head_a'], logit_adjust={}, logit_adjust_alpha=1.0)

    with torch.no_grad():
        conv_a.bias.fill_(float('inf'))
    assert torch.all(
        hm(x_ones, active_heads=['head_a'], logit_adjust={}, logit_adjust_alpha=1.0)[
            'head_a'
        ] == 1e4
    )
    with torch.no_grad():
        conv_a.bias.fill_(float('-inf'))
    assert torch.all(
        hm(x_ones, active_heads=['head_a'], logit_adjust={}, logit_adjust_alpha=1.0)[
            'head_a'
        ] == -1e4
    )


# ----- `NumericSafety` contracts
def test_numeric_safety_clamping_and_autocast():
    '''
    Given: `NumericSafety` instances with clamping enabled or disabled.
    When: Clamping tensors and entering `autocast_context`.
    Then: Enforce clamp bounds when enabled, pass through when disabled,
        and configure PyTorch CPU autocast context.
    '''
    ns_on = models_core.NumericSafety(
        enable_clamp=True,
        clamp_range=(0.0, 5.0),
        device='cpu',
    )
    x = torch.tensor([-1.0, 2.0, 6.0])
    assert torch.allclose(ns_on.clamp(x), torch.tensor([0.0, 2.0, 5.0]))

    ns_off = models_core.NumericSafety(
        enable_clamp=False,
        clamp_range=(0.0, 5.0),
        device='cpu',
    )
    assert torch.allclose(ns_off.clamp(x), x)

    ctx = ns_on.autocast_context(enable=True, dtype=torch.bfloat16)
    assert isinstance(ctx, torch.autocast)
    assert ctx.device == 'cpu'
    assert ctx.fast_dtype == torch.bfloat16
    with ctx:
        assert torch.is_autocast_enabled('cpu')
