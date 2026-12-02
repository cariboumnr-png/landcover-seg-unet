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

'''Boundary contract tests for `landseg.core` (ARCHITECTURE.md §4.1).'''

# third-party imports
import pytest
import torch
# local imports
import landseg.core as core


# ----- `DataSpecs` and metadata contracts
def test_image_band_classification_and_indexing():
    '''
    Given: `Meta.Image` band mappings with spectral, topo, and unknown.
    When: Querying `spec_channels` and `topo_channels`.
    Then: Classify bands case-insensitively while preserving indices.
    '''
    spec_img = _make_image_meta(
        band_map={'Red': 7, 'GREEN': 1, 'nir': 2, 'foo': 3}
    )
    assert spec_img.spec_channels == [7, 1, 2]
    assert not spec_img.topo_channels

    topo_img = _make_image_meta(
        band_map={
            'DEM': 4,
            'slope': 1,
            'cos_aspect': 2,
            'sin_aspect': 3,
            'tpi': 9,
        }
    )
    assert not topo_img.spec_channels
    assert topo_img.topo_channels == [4, 1, 2, 3, 9]

    unknown_img = _make_image_meta(band_map={'foo': 0, 'bar': 1})
    assert not unknown_img.spec_channels
    assert not unknown_img.topo_channels


def test_domains_and_dataspecs_contract(micro_dataspecs):
    '''
    Given: Multi-modal `Domains` and `DataSpecs` contract instances.
    When: Inspecting domain mappings, splits, and head metadata.
    Then: Preserve domain vectors, cardinality, and head definitions.
    '''
    domains = core.Domains(
        train=core.Domains.Dom(
            ids_domain={'blk1': 1},
            vec_domain={'blk1': [0.1, 0.2]},
        ),
        val=core.Domains.Dom(ids_domain=None, vec_domain=None),
        test=core.Domains.Dom(ids_domain=None, vec_domain=None),
        ids_num=3,
        vec_dim=2,
    )
    assert domains.train['ids_domain'] == {'blk1': 1}
    assert domains.train['vec_domain'] == {'blk1': [0.1, 0.2]}
    assert domains.ids_num == 3
    assert domains.vec_dim == 2

    assert micro_dataspecs.meta.image_specs.height_width == 32
    assert set(micro_dataspecs.heads.class_counts) == {'head_1', 'head_2'}


# ----- `MultiheadModelLike` protocol contract
def test_multihead_model_protocol_contract(mock_model):
    '''
    Given: A model stub conforming to `core.MultiheadModelLike`.
    When: Exercising protocol properties, head controls, and forward pass.
    Then: Produce head-keyed tensor dicts and support state round-trip.
    '''
    required_attrs = (
        'spatial_divisor',
        'logit_adjust_alpha',
        'parameters',
        'to',
        'train',
        'eval',
        'set_active_heads',
        'set_frozen_heads',
        'reset_heads',
        'set_logit_adjust_alpha',
        'state_dict',
        'load_state_dict',
    )
    for attr in required_attrs:
        assert hasattr(mock_model, attr)

    mock_model.set_active_heads(['head_1', 'head_2'])
    mock_model.set_frozen_heads(['head_1'])
    mock_model.set_logit_adjust_alpha(0.5)
    assert mock_model.logit_adjust_alpha == 0.5

    x = torch.zeros((2, 4, 16, 16), dtype=torch.float32)
    outputs = mock_model(x, ids_domain=None, vec_domain=None)
    assert set(outputs) == {'head_1', 'head_2'}
    assert outputs['head_1'].shape == (2, 2, 16, 16)

    state = mock_model.state_dict()
    mock_model.load_state_dict(state)
    mock_model.reset_heads()


# ----- `SessionStepSummary` and `SessionStepResults` contracts
def test_session_step_summary_as_dict_snapshot():
    '''
    Given: `SessionStepSummary` with training and validation results.
    When: Serializing via `.as_dict` and mutating original inputs.
    Then: Return an immutable snapshot preserving serialized values.
    '''
    training = core.TrainStepResults(
        total_objective=1.5,
        head_losses={'loss': 0.4},
    )
    validation = core.ValStepResults(
        head_metrics={'head1': core.AccumulatedMetrics(mean=0.6)}
    )
    summary = core.SessionStepSummary(
        phase_name='train',
        phase_index=0,
        phase_max_epoch=10,
        epoch_in_phase=3,
        global_epoch=3,
        is_phase_end=False,
        is_run_end=False,
        stop_reason=None,
        val_metrics_name='IoU from head1',
        val_metrics_value=0.6,
        best_value_so_far=0.6,
        best_epoch_so_far=3,
        is_best_epoch=True,
        raw_metrics=core.SessionStepResults(
            training=training,
            validation=validation,
        ),
    )
    snapshot = summary.as_dict
    assert snapshot['training'] == training.as_dict
    assert snapshot['validation'] == validation.as_dict
    assert snapshot['inference'] is None

    training.head_losses['loss'] = 99.0
    assert snapshot['training']['head_losses']['loss'] == 0.4


def test_session_step_results_objectives_and_metrics():
    '''
    Given: `SessionStepResults` in empty, single-head, weighted, and GEM.
    When: Tracking objectives and reading `target_objective`/`metrics`.
    Then: Format labels and compute mean, weighted, and GEM scores.
    '''
    empty = core.SessionStepResults()
    assert empty.target_metrics == -float('inf')
    assert empty.inference_metrics == -float('inf')

    val_single = core.ValStepResults(
        head_metrics=_make_head_metrics(head_1={'mean': 0.5})
    )
    res_single = core.SessionStepResults(validation=val_single)
    assert res_single.target_objective == 'IoU from [head_1] (simple mean)'
    res_single.track('gem', None)
    assert res_single.target_objective == 'IoU from [head_1] (simple mean)'
    assert res_single.target_metrics == pytest.approx(0.5)

    val_multi = core.ValStepResults(
        head_metrics=_make_head_metrics(
            head1={'mean': 0.6},
            head2={'mean': 0.9},
        ),
        mtl_metrics={'gem': 0.94},
    )
    res_multi = core.SessionStepResults(validation=val_multi)
    assert res_multi.target_metrics == pytest.approx(0.75)

    res_multi.track('iou', {'head1': 0.25, 'head2': 0.75})
    assert res_multi.target_objective == 'IoU = head1*0.25 + head2*0.75'
    assert res_multi.target_metrics == pytest.approx(0.825)

    res_multi.track('iou', {'head2': 2.0})
    assert res_multi.target_metrics == pytest.approx(0.9)

    res_multi.track('gem', None)
    assert (
        res_multi.target_objective == 'Global Exact Match over [head1 & head2]'
    )
    assert res_multi.target_metrics == pytest.approx(0.94)

    infer = core.InferStepResults(
        head_metrics=_make_head_metrics(
            head1={'mean': 0.7},
            head2={'mean': 0.9},
        )
    )
    infer_step = core.SessionStepResults(inference=infer)
    assert infer_step.inference_metrics == pytest.approx(0.8)


def test_session_step_results_active_class_and_partial_weights():
    '''
    Given: Multi-head `ValStepResults` with `ac_mean` and partial weights.
    When: Computing `target_metrics`.
    Then: Prefer non-zero `ac_mean` and default missing weights to `1.0`.
    '''
    val = core.ValStepResults(
        head_metrics=_make_head_metrics(
            head1={'mean': 0.4, 'ac_mean': 0.8},
            head2={'mean': 0.6, 'ac_mean': 0.0},
        )
    )
    res = core.SessionStepResults(validation=val)
    assert res.target_metrics == pytest.approx((0.8 + 0.6) / 2.0)

    res.track('iou', {'head1': 2.0, 'head2': 1.0})
    assert res.target_metrics == pytest.approx((2.0 * 0.8 + 1.0 * 0.6) / 3.0)


@pytest.mark.parametrize(
    ('metric_name', 'track_heads', 'mtl_metrics', 'pattern'),
    [
        ('foo', None, None, 'Invalid metric name'),
        ('gem', None, {}, 'No valid MTL metrics provided'),
        ('iou', [], None, 'Invalid tracking head'),
        ('iou', 'head', None, 'Invalid tracking head'),
        ('iou', {'head1': 'bad'}, None, 'weights need to be a number'),
    ],
)
def test_session_step_results_invalid_tracking_raises(
    metric_name,
    track_heads,
    mtl_metrics,
    pattern,
):
    '''
    Given: `SessionStepResults` with invalid metric or head-weight inputs.
    When: Tracking and reading `target_metrics`.
    Then: Raise `ValueError` matching the contract failure message.
    '''
    val = core.ValStepResults(
        head_metrics=_make_head_metrics(
            head1={'mean': 0.5},
            head2={'mean': 0.8},
        ),
        mtl_metrics=mtl_metrics or {},
    )
    res = core.SessionStepResults(validation=val)
    res.track(metric_name, track_heads)
    with pytest.raises(ValueError, match=pattern):
        _ = res.target_metrics


def test_infer_train_and_accumulated_metrics_contracts():
    '''
    Given: `InferStepResults`, `TrainStepResults`, and `AccumulatedMetrics`.
    When: Serializing, clearing losses, formatting strings, and locking.
    Then: Exclude tensors from `as_dict`, zero losses, and freeze attrs.
    '''
    assert core.InferStepResults().infer_inputs is None
    tensor_in = torch.zeros((3, 8, 8), dtype=torch.float32)
    populated = core.InferStepResults(
        head_metrics=_make_head_metrics(head1={'mean': 0.5}),
        mtl_metrics={'gem': 0.5},
        infer_inputs=tensor_in,
    )
    assert populated.infer_inputs is tensor_in
    assert 'infer_inputs' not in populated.as_dict
    assert populated.as_dict['mtl_metrics'] == {'gem': 0.5}

    train_res = core.TrainStepResults(
        total_objective=3.14,
        head_losses={'focal': 1.2, 'dice': 0.8},
        regularization={'consistency': 0.01},
    )
    train_res.clear()
    assert train_res.total_objective == 0.0
    assert train_res.head_losses == {'focal': 0.0, 'dice': 0.0}
    assert train_res.regularization == {'consistency': 0.0}

    metrics_all = core.AccumulatedMetrics(
        mean=0.5,
        ious={'1': 0.4, '2': 0.6},
    )
    assert metrics_all.as_str_list == [
        'Mean IoU (all): 0.5000',
        'Class IoU (all): cls1=0.4000|cls2=0.6000',
    ]
    metrics_active = core.AccumulatedMetrics(
        mean=0.5,
        ious={'1': 0.4},
        ac_mean=0.7,
        ac_ious={'1': 0.7},
    )
    assert metrics_active.as_str_list == [
        'Mean IoU (all): 0.5000',
        'Class IoU (all): cls1=0.4000',
        'Mean IoU (active): 0.7000',
        'Class IoU (active): cls1=0.7000',
    ]

    metrics_all.lock()
    with pytest.raises(AttributeError):
        metrics_all.mean = 0.9


# ----- private helpers
def _make_image_meta(*, band_map: dict[str, int]):
    '''Construct a minimal `Meta.Image` instance for testing.'''
    return core.Meta.Image(
        height_width=32,
        array_key='image',
        band_map=band_map,
    )


def _make_head_metrics(**heads) -> dict[str, core.AccumulatedMetrics]:
    '''Construct a `head_metrics` mapping from keyword overrides.'''
    return {
        name: core.AccumulatedMetrics(**kwargs)
        for name, kwargs in heads.items()
    }
