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

'''Trial analysis and ranking utilities.'''

# standard imports
import typing
# third-party imports
import optuna
import optuna.trial


# ----- public functions
def rank_trials(
    study_name: str,
    storage: str | None,
    *,
    top_k: int | None = None,
    ascending: bool | None = None,
) -> list[dict[str, typing.Any]]:
    '''
    Load a study, rank completed trials, and return serialized records.

    Args:
        study_name:
            Name of the Optuna study to load.
        storage:
            Optuna storage URL (for example, `'sqlite:///example.db'`).
        top_k:
            Optional maximum number of top trials to return.
        ascending:
            Optional explicit sort order (`True` for minimization,
            `False` for maximization). When `None`, inferred directly
            from `study.direction` (`AC-6`).

    Returns:
        list[dict[str, typing.Any]]:
            Ranked trial metadata dictionaries ready for JSON output.
    '''
    loaded_study = optuna.load_study(study_name=study_name, storage=storage)
    return rank_study_trials(
        loaded_study,
        top_k=top_k,
        ascending=ascending,
    )


def rank_study_trials(
    loaded_study: optuna.Study,
    *,
    top_k: int | None = None,
    ascending: bool | None = None,
) -> list[dict[str, typing.Any]]:
    '''
    Rank completed trials from an in-memory `optuna.Study` instance.

    Args:
        loaded_study:
            Loaded Optuna study containing trial records.
        top_k:
            Optional maximum number of top trials to return.
        ascending:
            Optional explicit sort order; defaults to `True` when
            `loaded_study.direction` is `MINIMIZE`, else `False`.

    Returns:
        list[dict[str, typing.Any]]:
            Ranked completed trial dictionaries.
    '''
    effective_ascending = (
        (
            getattr(loaded_study, 'direction', None)
            == optuna.study.StudyDirection.MINIMIZE
        )
        if ascending is None
        else bool(ascending)
    )

    completed = [
        t
        for t in loaded_study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    trials_sorted = sorted(
        completed,
        key=lambda t: float(t.value),  # type: ignore[arg-type]
        reverse=not effective_ascending,
    )
    if top_k is not None:
        trials_sorted = trials_sorted[:top_k]

    results: list[dict[str, typing.Any]] = []
    for rank, trial in enumerate(trials_sorted, start=1):
        assert trial.value is not None
        record: dict[str, typing.Any] = {
            'rank': rank,
            'trial_number': int(trial.number),
            'value': float(trial.value),
            'params': dict(trial.params),
            'run_id': trial.user_attrs.get('run_id'),
            'run_folder': trial.user_attrs.get('run_folder'),
            'duration_sec': trial.user_attrs.get('duration_sec'),
            'datetime_start': (
                trial.datetime_start.isoformat()
                if trial.datetime_start
                else None
            ),
            'datetime_complete': (
                trial.datetime_complete.isoformat()
                if trial.datetime_complete
                else None
            ),
        }
        results.append(record)
    return results
