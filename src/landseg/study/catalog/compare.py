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
Validation summary and held-out test comparison for catalog entries.

Public APIs:
    - `compare_entries`: Held-out test-split comparison across entries.
    - `summarize_entry_validation`: Pure validation-only summary stats.
'''

# standard imports
import copy
import statistics
import typing
# local imports
import landseg.artifacts as artifacts
import landseg.study.catalog.schema as schema


# ----- public functions
def summarize_entry_validation(
    entry: schema.BaselineCatalogEntry,
) -> dict[str, typing.Any]:
    '''
    Summarize validation-only `selection_metric` statistics across seeds.

    Operates strictly on `entry.runs[*]['selection_metric_value']` and
    `entry.representative_run`, never reading held-out `test` metrics
    (`entry.metrics_summary`) (ADR-0072 Invariant 3 / AC-4).

    Args:
        entry:
            Persisted `BaselineCatalogEntry` to summarize.

    Returns:
        dict[str, typing.Any]:
            Validation summary containing `metric`, `mean`, `std`, `n`,
            `representative_seed`, `representative_value`, and
            `per_seed`.

    Raises:
        artifacts.ArtifactError:
            If `entry.runs` is empty.
    '''
    if not entry.runs:
        raise artifacts.ArtifactError(
            f'Catalog entry {entry.entry_id!r} has no seed runs to summarize'
        )
    per_seed = {
        int(run['seed']): float(run['selection_metric_value'])
        for run in entry.runs
    }
    values = list(per_seed.values())
    n = len(values)
    mean = float(statistics.fmean(values))
    std = float(statistics.stdev(values)) if n > 1 else 0.0
    return {
        'metric': entry.selection_metric,
        'mean': mean,
        'std': std,
        'n': n,
        'representative_seed': int(entry.representative_run['seed']),
        'representative_value': float(
            entry.representative_run['selection_metric_value']
        ),
        'per_seed': per_seed,
    }


def compare_entries(
    candidate: schema.BaselineCatalogEntry,
    reference: schema.BaselineCatalogEntry,
    *,
    track_mode: str = 'max',
) -> dict[str, typing.Any]:
    '''
    Compare held-out `test` metrics between two catalog entries.

    Verifies matching `data_identity` before computing mean deltas,
    reference standard deviations, paired per-seed deltas across shared
    seeds, and directional `improved` verdicts (ADR-0072 AC-6).

    Args:
        candidate:
            Newer or promoted `BaselineCatalogEntry` under evaluation.
        reference:
            Anchor or superseded `BaselineCatalogEntry` reference.
        track_mode:
            Optimization mode (`'max'` for higher-is-better metrics or
            `'min'` for lower-is-better metrics).

    Returns:
        dict[str, typing.Any]:
            Structured comparison dictionary keyed by evaluation metric.

    Raises:
        ValueError:
            If `track_mode` is neither `'max'` nor `'min'`.
        artifacts.ArtifactError:
            If `data_identity` differs or no evaluation metrics overlap.
    '''
    if track_mode not in ('max', 'min'):
        raise ValueError(
            f"Unsupported track_mode {track_mode!r}; expected 'max' or 'min'"
        )
    if candidate.data_identity != reference.data_identity:
        raise artifacts.ArtifactError(
            f'Cannot compare catalog entries {candidate.entry_id!r} and '
            f'{reference.entry_id!r}: data_identity mismatch'
        )
    shared_metrics = [
        m
        for m in candidate.evaluation_metrics
        if m in candidate.metrics_summary and m in reference.metrics_summary
    ]
    if not shared_metrics:
        raise artifacts.ArtifactError(
            f'Catalog entries {candidate.entry_id!r} and '
            f'{reference.entry_id!r} share no evaluation metrics'
        )

    cand_by_seed = {int(r['seed']): r for r in candidate.runs}
    ref_by_seed = {int(r['seed']): r for r in reference.runs}
    shared_seeds = sorted(cand_by_seed.keys() & ref_by_seed.keys())

    metrics_cmp = {
        metric_name: _compare_single_metric(
            metric_name,
            candidate_stats=candidate.metrics_summary[metric_name],
            reference_stats=reference.metrics_summary[metric_name],
            cand_by_seed=cand_by_seed,
            ref_by_seed=ref_by_seed,
            shared_seeds=shared_seeds,
            track_mode=track_mode,
        )
        for metric_name in shared_metrics
    }
    return {
        'candidate_entry_id': candidate.entry_id,
        'reference_entry_id': reference.entry_id,
        'track_mode': track_mode,
        'data_identity': copy.deepcopy(candidate.data_identity),
        'metrics': metrics_cmp,
    }


# ----- private helpers
def _compare_single_metric(  # pylint: disable=too-many-arguments
    metric_name: str,
    *,
    candidate_stats: typing.Mapping[str, float | int],
    reference_stats: typing.Mapping[str, float | int],
    cand_by_seed: typing.Mapping[int, typing.Mapping[str, typing.Any]],
    ref_by_seed: typing.Mapping[int, typing.Mapping[str, typing.Any]],
    shared_seeds: typing.Sequence[int],
    track_mode: str,
) -> dict[str, typing.Any]:
    '''Compute cross-seed and paired seed deltas for one test metric.'''
    cand_mean = float(candidate_stats['mean'])
    ref_mean = float(reference_stats['mean'])
    delta = cand_mean - ref_mean
    improved = delta < 0.0 if track_mode == 'min' else delta > 0.0
    paired = {
        seed: (
            float(cand_by_seed[seed]['evaluation_metrics'][metric_name])
            - float(ref_by_seed[seed]['evaluation_metrics'][metric_name])
        )
        for seed in shared_seeds
        if (
            metric_name in cand_by_seed[seed]['evaluation_metrics']
            and metric_name in ref_by_seed[seed]['evaluation_metrics']
        )
    }
    return {
        'candidate_mean': cand_mean,
        'candidate_std': float(candidate_stats['std']),
        'candidate_n': int(candidate_stats['n']),
        'reference_mean': ref_mean,
        'reference_std': float(reference_stats['std']),
        'reference_n': int(reference_stats['n']),
        'mean_delta': delta,
        'improved': improved,
        'per_seed_deltas': paired,
    }
