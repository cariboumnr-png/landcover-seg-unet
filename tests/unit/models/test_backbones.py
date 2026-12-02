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

'''Boundary unit tests for `landseg.models.backbones`.'''

# third-party imports
import pytest
import torch
# local imports
import landseg.models.backbones as models_backbones
import tests.fixtures.configs as fixture_configs


# ----- `build_unet_backbone` contracts
@pytest.mark.parametrize(
    ('body_type', 'bottleneck'),
    [
        ('unet', 'conv'),
        ('unetpp', 'conv'),
        ('unetppp', 'conv'),
        ('unet', 'transformer'),
        ('unet', 'hybrid'),
    ],
)
def test_build_unet_backbone_variants_and_forward_shapes(
    body_type: str,
    bottleneck: str,
):
    '''
    Given: A valid UNet body variant and bottleneck configuration at micro
        channel width (`base_ch=4`) and `input_size=32`.
    When: Building via `models_backbones.build_unet_backbone` and running a
        forward pass.
    Then: Return a `Backbone` with `spatial_divisor == 16`,
        `out_channels == 4`, and matching spatial output shape.
    '''
    cfg = fixture_configs.make_unet_backbone_config(
        body_type=body_type,
        base_ch=4,
        bottleneck=bottleneck,  # type: ignore[arg-type]
    )
    backbone = models_backbones.build_unet_backbone(
        in_ch=3,
        input_size=32,
        config=cfg,
    )
    assert isinstance(backbone, models_backbones.Backbone)
    assert backbone.spatial_divisor == 16
    assert backbone.out_channels == 4

    out = backbone(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 4, 32, 32)


def test_build_unet_backbone_validation_errors():
    '''
    Given: An unknown backbone body type or spatially indivisible input.
    When: Calling `models_backbones.build_unet_backbone`.
    Then: Raise `ValueError` describing the invalid body or divisor rule.
    '''
    bad_body = fixture_configs.make_unet_backbone_config(
        body_type='invalid',
        base_ch=4,
    )
    with pytest.raises(ValueError, match='Invalid backbone body: invalid'):
        models_backbones.build_unet_backbone(in_ch=3, input_size=32, config=bad_body)

    good_cfg = fixture_configs.make_unet_backbone_config(
        body_type='unet',
        base_ch=4,
    )
    with pytest.raises(ValueError, match='is not divisible by'):
        models_backbones.build_unet_backbone(in_ch=3, input_size=15, config=good_cfg)
