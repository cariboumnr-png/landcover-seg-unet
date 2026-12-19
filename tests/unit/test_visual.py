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

'''Boundary contract tests for `landseg.visual` (ARCHITECTURE.md §4.13).'''

# standard imports
import pathlib
# third-party imports
import matplotlib
import matplotlib.pyplot
import numpy
import pytest
import torch
# local imports
import landseg.core as core
import landseg.visual as visual

matplotlib.use('Agg')


# ----- palettes and colorization
def test_colorize_and_reference_palettes():
    '''
    Given: 2D class tensors, float maps, and canonical reference palettes.
    When: Calling `colorize` and `colorize_continuous`.
    Then: Return `uint8` 3D RGB tensors and raise `ValueError` on 3D input.
    '''
    canvas = torch.tensor([[0, 1], [2, 0]], dtype=torch.long)
    palette = {'0': [0, 0, 0], '1': [255, 0, 0], '2': [0, 255, 0]}
    rgb = visual.colorize(canvas, palette=palette)
    assert rgb.shape == (3, 2, 2)
    assert rgb.dtype == torch.uint8
    assert rgb[:, 0, 1].tolist() == [255, 0, 0]

    err_rgb = visual.colorize(
        torch.tensor([[0, 1]], dtype=torch.long),
        palette=visual.DEFAULT_ERROR_PALETTE,
    )
    assert err_rgb[:, 0, 0].tolist() == [255, 140, 0]
    assert err_rgb[:, 0, 1].tolist() == [40, 40, 40]

    nlcd_rgb = visual.colorize(
        torch.tensor([[1, 2]], dtype=torch.long),
        palette=visual.NLCD_16_PALETTE,
    )
    assert nlcd_rgb[:, 0, 0].tolist() == [70, 107, 159]
    fri_rgb = visual.colorize(
        torch.tensor([[1, 2]], dtype=torch.long),
        palette=visual.FORESTRY_FRI_PALETTE,
    )
    assert fri_rgb[:, 0, 0].tolist() == [34, 139, 34]

    cont_rgb = visual.colorize_continuous(
        torch.tensor([[0.0, 0.5], [1.0, 0.2]], dtype=torch.float32),
        cmap='viridis',
    )
    assert cont_rgb.shape == (3, 2, 2) and cont_rgb.dtype == torch.uint8
    assert cont_rgb.sum() > 0

    with pytest.raises(ValueError, match='2D'):
        visual.colorize(torch.zeros((2, 2, 2), dtype=torch.long))
    with pytest.raises(ValueError, match='2D'):
        visual.colorize_continuous(torch.zeros((2, 2, 2), dtype=torch.float32))


# ----- training curves and prediction previews
def test_generate_training_curves_variants(tmp_path: pathlib.Path):
    '''
    Given: Multi-head, serialized `SessionStepSummary`, and empty step lists.
    When: Calling `generate_training_curves`.
    Then: Save non-empty PNG figures and raise `ValueError` when empty.
    '''
    steps = [
        {
            'epoch_in_phase': 1,
            'training': {'total_objective': 1.5},
            'validation': {
                'head_metrics': {
                    'landcover': {'mean': 0.40},
                    'species': {'mean': 0.30},
                },
                'mtl_metrics': {'gem': 0.35},
            },
        },
        {
            'epoch_in_phase': 2,
            'training': {'total_objective': 1.0},
            'validation': {
                'head_metrics': {
                    'landcover': {'mean': 0.65},
                    'species': {'mean': 0.55},
                },
                'mtl_metrics': {'gem': 0.60},
            },
        },
    ]
    curve_fp = tmp_path / 'plots' / 'training_curves.png'
    assert visual.generate_training_curves(steps, curve_fp) == curve_fp
    assert curve_fp.is_file() and curve_fp.stat().st_size > 0

    summary_steps = [
        core.SessionStepSummary(
            phase_name='train',
            phase_index=0,
            phase_max_epoch=2,
            epoch_in_phase=idx,
            global_epoch=idx,
            is_phase_end=False,
            is_run_end=False,
            stop_reason=None,
            val_metrics_name='IoU from landcover',
            val_metrics_value=0.45 + 0.15 * idx,
            best_value_so_far=0.45 + 0.15 * idx,
            best_epoch_so_far=idx,
            is_best_epoch=True,
            raw_metrics=core.SessionStepResults(
                training=core.TrainStepResults(total_objective=1.5 - 0.3 * idx),
                validation=core.ValStepResults(
                    head_metrics={
                        'landcover': core.AccumulatedMetrics(mean=0.45)
                    }
                ),
            ),
        ).as_dict
        for idx in (1, 2)
    ]
    summary_fp = tmp_path / 'plots' / 'summary_curves.png'
    assert visual.generate_training_curves(summary_steps, summary_fp).is_file()

    loss_only_fp = tmp_path / 'plots' / 'loss_only.png'
    loss_only_out = visual.generate_training_curves(
        [{'epoch_in_phase': 1, 'training': {'total_objective': 1.5}}],
        loss_only_fp,
    )
    assert loss_only_out.is_file()

    with pytest.raises(ValueError, match='No training step records found'):
        visual.generate_training_curves([], tmp_path / 'empty.png')


def test_prediction_previews_and_render_helpers(tmp_path: pathlib.Path):
    '''
    Given: Complete, unlabeled, empty, and invalid `InferStepResults` inputs.
    When: Generating qualitative previews and rendering PNGs headlessly.
    Then: Save per-head PNGs, skip empties, close figures, and fail cleanly.
    '''
    specs = _make_preview_dataspecs(
        band_map={'red': 2, 'green': 1, 'blue': 0, 'nir': 3},
        color_map={'0': [0, 0, 0], '1': [255, 0, 0]},
    )
    previews_dir = tmp_path / 'previews'
    target = previews_dir / 'h1_preview.png'

    none_figs = visual.generate_prediction_previews(None, specs, {'h1': target})
    assert not none_figs
    empty_figs = visual.generate_prediction_previews(
        core.InferStepResults(),
        specs,
        {'h1': target},
    )
    assert not empty_figs

    infer_inputs = torch.zeros((4, 32, 32), dtype=torch.float32)
    infer_inputs[2] = 1.0
    full_infer = core.InferStepResults(
        infer_inputs=infer_inputs,
        infer_labels={'h1': torch.ones((32, 32), dtype=torch.long)},
        infer_preds={'h1': torch.ones((32, 32), dtype=torch.long)},
        infer_errors={'h1': torch.ones((32, 32), dtype=torch.long)},
    )
    figs = visual.generate_prediction_previews(
        full_infer,
        specs,
        {'h1': target},
    )
    assert figs['h1'] == target and target.is_file()

    unlabeled_fp = previews_dir / 'h1_unlabeled.png'
    unlabeled = core.InferStepResults(
        infer_inputs=torch.zeros((1, 32, 32), dtype=torch.float32),
        infer_preds={'h1': torch.ones((32, 32), dtype=torch.long)},
    )
    unlabeled_figs = visual.generate_prediction_previews(
        unlabeled,
        specs,
        {'h1': unlabeled_fp},
    )
    assert unlabeled_figs['h1'].is_file()

    with pytest.raises(ValueError, match='Missing output for head'):
        visual.generate_prediction_previews(unlabeled, specs, {})

    _assert_qualitative_and_render_helpers(tmp_path, target)


def _assert_qualitative_and_render_helpers(
    tmp_path: pathlib.Path,
    target: pathlib.Path,
) -> None:
    '''Assert qualitative preview figure output and PNG render errors.'''
    img = numpy.zeros((32, 32, 3), dtype=numpy.float32)
    gt = numpy.zeros((32, 32), dtype=numpy.int32)
    pred = numpy.ones((32, 32), dtype=numpy.int32)
    qual_fp = tmp_path / 'qual.png'
    qual_fig = visual.plot_qualitative_predictions(
        img,
        gt,
        pred,
        (pred != gt).astype(numpy.int32),
        save_path=qual_fp,
        show=False,
    )
    assert qual_fig is not None
    assert qual_fp.is_file()

    visual.render_prediction_preview([target])
    visual.render_training_curves(_save_sample_png(tmp_path / 'curve.png'))
    assert not matplotlib.pyplot.get_fignums()

    with pytest.raises(FileNotFoundError, match='No preview PNG paths'):
        visual.render_prediction_preview([])
    with pytest.raises(FileNotFoundError, match='No preview PNG found'):
        visual.render_prediction_preview([tmp_path / 'missing_preview.png'])
    with pytest.raises(FileNotFoundError, match='No training curve PNG found'):
        visual.render_training_curves(tmp_path / 'missing_curve.png')


# ----- diagnostics and spatial layouts
def test_confusion_matrix_and_per_class_metrics(tmp_path: pathlib.Path):
    '''
    Given: Confusion matrices and per-class metric tensors/mappings.
    When: Plotting confusion matrices and per-class bars headlessly.
    Then: Save PNGs and raise `ValueError`/`TypeError` on invalid shapes.
    '''
    cm_fp = tmp_path / 'cm.png'
    cm_fig = visual.plot_confusion_matrix(
        torch.tensor([[50, 10], [5, 35]], dtype=torch.int64),
        normalize=True,
        save_path=cm_fp,
        show=False,
    )
    assert cm_fig is not None
    assert cm_fp.is_file()

    cm_lbl_fp = tmp_path / 'cm_labels.png'
    cm_lbl_fig = visual.plot_confusion_matrix(
        numpy.array([[10, 2], [1, 9]], dtype=numpy.int32),
        class_names=['Water', 'Forest'],
        normalize=False,
        save_path=cm_lbl_fp,
        show=False,
    )
    assert cm_lbl_fig is not None
    assert cm_lbl_fp.is_file()

    with pytest.raises(ValueError, match='square'):
        visual.plot_confusion_matrix(numpy.zeros((3, 4)))

    pc_fp = tmp_path / 'per_class.png'
    pc_dict_fig = visual.plot_per_class_metrics(
        {'Water': 0.88, 'Forest': 0.76},
        metric_name='IoU',
        save_path=pc_fp,
        show=False,
    )
    assert pc_dict_fig is not None
    assert pc_fp.is_file()

    pc_tensor_fig = visual.plot_per_class_metrics(
        torch.tensor([0.9, 0.75], dtype=torch.float32),
        class_names=['A', 'B'],
        show=False,
    )
    assert pc_tensor_fig is not None
    with pytest.raises(TypeError, match='Unsupported'):
        visual.plot_per_class_metrics('invalid_string_payload')  # type: ignore


def test_spatial_grid_frequencies_and_composite(tmp_path: pathlib.Path):
    '''
    Given: Grid coordinates, class counts, and multi-band spectral arrays.
    When: Plotting grid layouts, class frequencies, and spectral composites.
    Then: Render and save figures while rejecting invalid dimensions/bands.
    '''
    grid_fp = tmp_path / 'grid.png'
    grid_fig = visual.plot_grid_layout(
        {'rows': 3, 'cols': 4},
        aoi_splits={'train': [(0, 0)], 'val': [(2, 0)], 'test': [(3, 2)]},
        save_path=grid_fp,
        show=False,
    )
    assert grid_fig is not None
    assert grid_fp.is_file()

    tile_fig = visual.plot_grid_layout(
        {'rows': 2, 'cols': 2},
        aoi_splits={'train': ['tile_0_0'], 'val': ['tile_0_1']},
        show=False,
    )
    assert tile_fig is not None
    assert visual.plot_grid_layout(['a', 'b', 'c'], show=False) is not None

    freq_fp = tmp_path / 'freq.png'
    freq_fig = visual.plot_class_frequencies(
        {'0': 150000, '1': 45000, '2': 2000},
        class_names=['Water', 'Forest', 'Urban'],
        save_path=freq_fp,
        show=False,
    )
    assert freq_fig is not None
    assert freq_fp.is_file()
    assert visual.plot_class_frequencies({}, show=False) is not None

    rng = numpy.random.default_rng(0)
    comp_fp = tmp_path / 'comp.png'
    chw_fig = visual.plot_spectral_composite(
        rng.random((4, 32, 32), dtype=numpy.float32),
        bands=(2, 1, 0),
        save_path=comp_fp,
        show=False,
    )
    assert chw_fig is not None
    assert comp_fp.is_file()

    hwc_fig = visual.plot_spectral_composite(
        rng.random((32, 32, 4), dtype=numpy.float32),
        bands=(0, 1, 2),
        show=False,
    )
    assert hwc_fig is not None

    tensor_fig = visual.plot_spectral_composite(
        torch.from_numpy(rng.random((4, 32, 32), dtype=numpy.float32)),
        bands=(3, 2, 1),
        show=False,
    )
    assert tensor_fig is not None

    with pytest.raises(ValueError, match='3D'):
        visual.plot_spectral_composite(numpy.zeros((32, 32), dtype=numpy.float32))
    with pytest.raises(IndexError, match='exceed'):
        visual.plot_spectral_composite(
            numpy.zeros((3, 32, 32), dtype=numpy.float32),
            bands=(0, 1, 5),
        )

def test_save_class_preview_offsets_and_nodata(tmp_path: pathlib.Path):
    '''
    Given: 1-based, 0-based, and single-class masks with nodata.
    When: Exporting PNG previews via `visual.save_class_preview`.
    Then: Render nodata as black without colliding with class `0`.
    '''
    cls_preview_fp = tmp_path / 'class_preview.png'
    cls_map = numpy.array([[0, 1], [2, 255]], dtype=numpy.uint8)
    out_fp = visual.save_class_preview(cls_map, cls_preview_fp, nodata_value=255)
    assert out_fp == cls_preview_fp and cls_preview_fp.is_file()
    loaded = matplotlib.pyplot.imread(cls_preview_fp)
    assert loaded.shape[:2] == (2, 2) and loaded.shape[2] in (3, 4)

    zero_fp = tmp_path / 'class_preview_0b.png'
    visual.save_class_preview(
        numpy.array([[0, 1], [255, 0]], dtype=numpy.uint8),
        zero_fp,
        class_index_offset=0,
        nodata_value=255,
    )
    loaded_0b = matplotlib.pyplot.imread(zero_fp)[..., :3]
    assert float(loaded_0b[1, 0].max()) == 0.0
    assert float(loaded_0b[0, 0].max()) > 0.0

    single_fp = tmp_path / 'class_preview_single.png'
    visual.save_class_preview(
        numpy.array([[1, 255]], dtype=numpy.uint8),
        single_fp,
        class_index_offset=1,
        nodata_value=255,
    )
    loaded_single = matplotlib.pyplot.imread(single_fp)[..., :3]
    assert float(loaded_single[0, 1].max()) == 0.0


# ----- private helpers
def _save_sample_png(fpath: pathlib.Path) -> pathlib.Path:
    '''Save a small line-plot PNG to `fpath` and return it.'''
    fpath.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = matplotlib.pyplot.subplots()
    ax.plot([0, 1], [0, 1])
    fig.savefig(fpath)
    matplotlib.pyplot.close(fig)
    return fpath


def _make_preview_dataspecs(
    *,
    band_map: dict[str, int] | None = None,
    color_map: dict[str, list[int]] | None = None,
) -> core.DataSpecs:
    '''Create minimal `DataSpecs` for preview rendering tests.'''
    return core.DataSpecs(
        name='mock',
        mode='test_only',
        meta=core.Meta(
            test_blks_grid=(1, 1),
            blk_bytes=100,
            label_color_map=color_map or {},
            image_specs=core.Meta.Image(
                height_width=32,
                array_key='image',
                band_map=band_map or {},
            ),
            label_specs=core.Meta.Label(
                array_key='label',
                ignore_index=0,
            ),
        ),
        heads=core.Heads(
            class_counts={'h1': [2]},
            logits_adjust={'h1': [0.0]},
            head_parent={'h1': None},
            head_parent_cls={'h1': None},
            taxonomy={},
            similarity_matrices={},
        ),
        splits=core.Splits(train={}, val={}, test={}),
        domains=core.Domains(
            train=core.Domains.Dom(ids_domain=None, vec_domain=None),
            val=core.Domains.Dom(ids_domain=None, vec_domain=None),
            test=core.Domains.Dom(ids_domain=None, vec_domain=None),
            ids_num=0,
            vec_dim=0,
        ),
    )
