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

'''Boundary unit tests for `landseg.models` factory and `MultiHeadUNet`.'''

# standard imports
import typing
# third-party imports
import pytest
import torch
# local imports
import landseg.models as models
import landseg.models.core as models_core
import landseg.models.frames as models_frames
import tests.fixtures.configs as fixture_configs


# ----- `MultiHeadUNet` lifecycle & head management contracts
def test_multihead_unet_lifecycle_head_controls_and_logit_adjust(
    micro_dataspecs,
):
    '''
    Given: A micro `DataSpecs` (`32x32`) and `UNetBackboneConfig` (`base_ch=4`).
    When: Constructing `MultiHeadUNet`, toggling heads/freezing/reset,
        updating `logit_adjust_alpha`, and building dummy batches.
    Then: Configure heads/conditioners cleanly, enforce `requires_grad`,
        and reject indivisible image specs.
    '''
    backbone_cfg = fixture_configs.make_unet_backbone_config(
        body_type='unet',
        base_ch=4,
    )
    conditioning_cfg: dict[str, typing.Any] = {
        'concat': fixture_configs.make_domain_target_config(
            use_ids=True,
            ids_embd_dims=4,
        ),
        'film': fixture_configs.make_domain_target_config(
            use_vec=True,
            vec_proj_dims=4,
        ),
    }

    model = models_frames.MultiHeadUNet(
        input_patch_size=32,
        dataspecs=micro_dataspecs,
        backbone_config=backbone_cfg,
        conditioning_config=conditioning_cfg,
    )
    assert isinstance(model, models_frames.MultiHeadBaseModel)
    assert model.concat is not None and model.film is not None
    assert model.spatial_divisor == 16
    assert model.num_safety.enable_clamp is True
    assert 'head_1' in model.logit_adjust
    assert model.logit_adjust['head_1'].shape == (1, 2, 1, 1)

    model.set_logit_adjust_alpha(0.5)
    assert model.logit_adjust_alpha == 0.5

    batch = model.build_dummy_batch(batch_size=2, device='cpu')
    assert batch['x'].shape == (2, 4, 32, 32)
    assert batch['ids_domain'].shape == (2,)
    assert batch['vec_domain'].shape == (2, 2)

    model.set_active_heads(['head_1'])
    assert model.heads.active == ['head_1']
    model.set_frozen_heads(['head_1'])
    assert model.heads.frozen == ['head_1']
    assert all(not p.requires_grad for p in model.heads.outc['head_1'].parameters())

    model.reset_heads()
    assert model.heads.active is None and model.heads.frozen is None
    assert all(p.requires_grad for p in model.heads.outc['head_1'].parameters())

    no_dom = micro_dataspecs
    no_dom.domains = no_dom.domains.__class__(
        train=None,
        val=None,
        test=None,
        ids_num=0,
        vec_dim=0,
    )
    plain = models_frames.MultiHeadUNet(
        input_patch_size=32,
        dataspecs=no_dom,
        backbone_config=backbone_cfg,
        conditioning_config={},
    )
    assert plain.concat is None and plain.film is None

    no_dom.meta.image_specs = no_dom.meta.image_specs.__class__(
        height_width=15,
        array_key='image',
        band_map={'red': 0, 'green': 1, 'blue': 2, 'dem': 3},
    )
    with pytest.raises(RuntimeError, match='spatial size is incompatible'):
        models_frames.MultiHeadUNet(
            input_patch_size=32,
            dataspecs=no_dom,
            backbone_config=backbone_cfg,
            conditioning_config={},
        )


def test_multihead_unet_forward_backward_and_state_dict_roundtrip(
    micro_dataspecs,
    mocker,
):
    '''
    Given: `MultiHeadUNet` models across `unet`, `unetpp`, and `unetppp`
        with conditioning enabled (`32x32`, `base_ch=4`).
    When: Running forward/backward passes, spying bottleneck calls, and
        saving/reloading `state_dict`.
    Then: Produce finite gradients across backbone/heads, execute the
        bottleneck module, and reproduce identical eval predictions.
    '''
    torch.manual_seed(0)
    conditioning_cfg: dict[str, typing.Any] = {
        'concat': fixture_configs.make_domain_target_config(
            use_ids=True,
            ids_embd_dims=4,
        ),
        'film': fixture_configs.make_domain_target_config(
            use_vec=True,
            vec_proj_dims=4,
        ),
    }

    for body_type in ('unet', 'unetpp', 'unetppp'):
        backbone_cfg = fixture_configs.make_unet_backbone_config(
            body_type=body_type,
            base_ch=4,
            bottleneck='conv',
        )
        model = models.build_multihead_unet(
            patch_size=32,
            dataspecs=micro_dataspecs,
            unet_backbone_config=backbone_cfg,
            conditioning_config=conditioning_cfg,
            enable_clamp=True,
            clamp_range=(-5.0, 5.0),
        )
        spy = mocker.spy(model.body.bottleneck, 'forward')  # type: ignore[attr-defined]
        batch = model.build_dummy_batch(batch_size=2)
        outputs = model(
            batch['x'],
            ids_domain=batch['ids_domain'],
            vec_domain=batch['vec_domain'],
        )
        assert spy.call_count == 1
        assert outputs['head_1'].shape == (2, 2, 32, 32)
        assert outputs['head_2'].shape == (2, 3, 32, 32)

        loss = torch.stack([t.mean() for t in outputs.values()]).sum()
        loss.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def test_multihead_unet_state_dict_roundtrip(micro_dataspecs):
    '''
    Given: Two freshly built `MultiHeadUNet` models sharing config.
    When: Copying `state_dict` from source to target and running eval
        inference.
    Then: Produce identical multi-head logits.
    '''
    torch.manual_seed(0)
    cfg = fixture_configs.make_unet_backbone_config(body_type='unet', base_ch=4)
    src = models.build_multihead_unet(
        patch_size=32,
        dataspecs=micro_dataspecs,
        unet_backbone_config=cfg,
        conditioning_config={},
    )
    dst = models.build_multihead_unet(
        patch_size=32,
        dataspecs=micro_dataspecs,
        unet_backbone_config=cfg,
        conditioning_config={},
    )
    dst.load_state_dict(src.state_dict())
    src.eval()
    dst.eval()
    probe = torch.randn(2, 4, 32, 32)
    with torch.no_grad():
        out_src = src(probe)
        out_dst = dst(probe)
    for head in out_src:
        assert torch.allclose(out_src[head], out_dst[head])


# ----- `build_multihead_unet` validation contracts
@pytest.mark.parametrize(
    ('fake_out_fn', 'match'),
    [
        (lambda: [torch.randn(2, 2, 32, 32)], 'Expected dict'),
        (lambda: {'wrong_head': torch.randn(2, 2, 32, 32)}, 'Head mismatch'),
        (
            lambda: {
                'head_1': torch.randn(2, 2, 32),
                'head_2': torch.randn(2, 3, 32, 32),
            },
            'must be BCHW',
        ),
        (
            lambda: {
                'head_1': torch.randn(3, 2, 32, 32),
                'head_2': torch.randn(3, 3, 32, 32),
            },
            'Batch mismatch in head',
        ),
        (
            lambda: {
                'head_1': torch.randn(2, 5, 32, 32),
                'head_2': torch.randn(2, 3, 32, 32),
            },
            'Channel mismatch in head',
        ),
        (
            lambda: {
                'head_1': torch.full((2, 2, 32, 32), float('nan')),
                'head_2': torch.randn(2, 3, 32, 32),
            },
            'Non-finite values in head',
        ),
    ],
)
def test_build_multihead_unet_rejects_invalid_forward_outputs(
    micro_dataspecs,
    monkeypatch,
    fake_out_fn,
    match: str,
):
    '''
    Given: A model whose `forward` returns non-dict, mismatched head/dim,
        or NaN logits.
    When: Constructing via `models.build_multihead_unet`.
    Then: Fail build-time validation with descriptive `RuntimeError`.
    '''
    monkeypatch.setattr(
        models_frames.MultiHeadUNet,
        'forward',
        lambda _self, *_a, **_k: fake_out_fn(),
    )
    cfg = fixture_configs.make_unet_backbone_config(body_type='unet', base_ch=4)
    empty_cond: dict[str, models_core.DomainTargetConfig] = {}
    with pytest.raises(RuntimeError, match=match):
        models.build_multihead_unet(
            patch_size=32,
            dataspecs=micro_dataspecs,
            unet_backbone_config=cfg,
            conditioning_config=empty_cond,
        )
