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

'''Lazy lightweight `MultiheadModelLike` protocol stub builders.'''

from __future__ import annotations

# standard imports
import typing

if typing.TYPE_CHECKING:
    import torch


# ----- public builders
def make_fake_multihead_model(spatial_divisor: int = 16) -> torch.nn.Module:
    '''
    Build a lightweight model stub conforming to `MultiheadModelLike`.

    Args:
        spatial_divisor:
            Spatial divisibility factor exposed on the model stub.

    Returns:
        torch.nn.Module:
            Minimal PyTorch module implementing multi-head contracts.
    '''
    # pylint: disable=import-outside-toplevel
    import torch as torch_mod

    class _FakeMultiheadModel(torch_mod.nn.Module):
        '''Lightweight multihead model stub for unit tests.'''

        def __init__(self, divisor: int):
            super().__init__()
            self.conv = torch_mod.nn.Conv2d(4, 2, kernel_size=1)
            self.linear = torch_mod.nn.Linear(2, 2)
            self.spatial_divisor = divisor
            self.active_heads: list[str] | None = None
            self.frozen_heads: list[str] | None = None
            self.logit_adjust_alpha: float = 1.0

        def set_active_heads(self, active_heads: list[str] | None) -> None:
            '''Activate specified heads for forward inference.'''
            self.active_heads = active_heads

        def set_frozen_heads(self, frozen_heads: list[str] | None) -> None:
            '''Record frozen head names on stub state.'''
            self.frozen_heads = frozen_heads

        def reset_heads(self) -> None:
            '''Reset active and frozen head selections.'''
            self.active_heads = None
            self.frozen_heads = None

        def set_logit_adjust_alpha(self, alpha: float) -> None:
            '''Update logit adjustment scaling factor.'''
            self.logit_adjust_alpha = alpha

        def forward(
            self,
            x: torch_mod.Tensor,
            ids_domain: torch_mod.Tensor | None = None,
            vec_domain: torch_mod.Tensor | None = None,
        ) -> typing.Any:
            '''Run minimal linear or per-head 1x1 conv forward pass.'''
            _ = ids_domain, vec_domain
            if x.dim() == 2:
                return self.linear(x)
            assert self.active_heads is not None
            return {head: self.conv(x) for head in self.active_heads}

    return _FakeMultiheadModel(spatial_divisor)
