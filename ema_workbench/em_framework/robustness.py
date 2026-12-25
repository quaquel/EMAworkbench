"""Robustness metrics, for use during a search and on the results of perform_experiments.

A robustness metric reduces the performance of a policy over a set of scenarios
to a single score. Following `McPhail et al. (2018) <https://doi.org/10.1002/2017EF000649>`_,
this has three steps: transform the performance, e.g., to :func:`regret`, select
the scenarios to use, and aggregate over them. The last two are the robustness
function: a :class:`ScalarOutcome` with a function that takes the values of one
policy over all scenarios.

The same robustness functions can be used in :func:`robust_optimize` and in
:func:`robustness_scores`.

A score does not show where a policy fails. :func:`acceptable`, :func:`failures`
and :func:`regret` return a value for each experiment, which can also be used in
scenario discovery.

"""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .outcomes import ScalarOutcome

__all__ = ["acceptable", "failures", "regret", "robustness_scores", "satisficing"]


def _score(
    functions: Iterable[ScalarOutcome], outcomes: dict[str, np.ndarray]
) -> dict[str, float]:
    """Apply robustness functions to the outcomes of a single policy."""
    return {
        f.name: f.function(*(outcomes[name] for name in f.variable_name))
        for f in functions
    }


def robustness_scores(
    experiments: pd.DataFrame,
    outcomes: dict[str, np.ndarray],
    functions: Iterable[ScalarOutcome],
) -> pd.DataFrame:
    """Calculate the robustness of each policy.

    Parameters
    ----------
    experiments : DataFrame
    outcomes : dict
        the outcomes of the experiments, or their :func:`regret`
    functions : collection of ScalarOutcome
        the robustness functions, as in :func:`robust_optimize`

    Returns
    -------
    DataFrame
        with a row for each policy and a column for each robustness function

    Raises
    ------
    ValueError
        if a robustness function has no function, or uses an unknown outcome

    Notes
    -----
    If there are several models, each combination of a model and a scenario
    counts as a scenario.

    """
    functions = list(functions)
    for f in functions:
        if f.function is None:
            raise ValueError(f"robustness function {f.name} has no function")
        if unknown := set(f.variable_name) - set(outcomes):
            raise ValueError(f"{f.name} uses unknown outcomes: {sorted(unknown)}")

    codes, policies = pd.factorize(experiments["policy"])
    scores = [
        _score(functions, {k: v[codes == i] for k, v in outcomes.items()})
        for i in range(len(policies))
    ]
    return pd.DataFrame(
        scores,
        index=pd.Index(policies, name="policy"),
        columns=[f.name for f in functions],
    )


def _check_bounds(bounds: dict[str, tuple[float | None, float | None]]) -> None:
    """Check the bounds for acceptable performance."""
    if not bounds:
        raise ValueError("bounds are needed for at least one outcome")
    for outcome, (lower, upper) in bounds.items():
        if lower is None and upper is None:
            raise ValueError(f"{outcome} has no lower and no upper bound")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"the lower bound of {outcome} is above the upper bound")


def _within_bounds(
    data: Iterable[np.ndarray], bounds: Iterable[tuple[float | None, float | None]]
) -> np.ndarray:
    """Whether all outcomes are within their bounds, for each experiment."""
    within = True
    for values, (lower, upper) in zip(data, bounds, strict=True):
        if lower is not None:
            within = within & (values >= lower)
        if upper is not None:
            within = within & (values <= upper)
    return within


def _design(experiments: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Return the scenario and policy number of each experiment, and the policies.

    Each combination of a model and a scenario counts as a scenario.

    Raises
    ------
    ValueError
        if not every policy is run exactly once in every scenario

    """
    policy, policies = pd.factorize(experiments["policy"])
    scenario = experiments.groupby(
        ["model", "scenario"], observed=True, sort=False
    ).ngroup()
    scenario = scenario.to_numpy()

    n_runs = np.zeros((scenario.max(initial=-1) + 1, len(policies)), dtype=int)
    np.add.at(n_runs, (scenario, policy), 1)
    if not (n_runs == 1).all():
        raise ValueError(
            "comparing policies requires that every policy is run exactly once "
            "in every scenario"
        )
    return scenario, policy, policies


class _Satisfices:
    """Fraction of scenarios in which all outcomes are within their bounds."""

    def __init__(self, bounds):
        self.bounds = bounds

    def __call__(self, *data):
        data = [np.asarray(values, dtype=float) for values in data]
        if any(np.isnan(values).any() for values in data):
            return np.nan
        return float(np.mean(_within_bounds(data, self.bounds)))


def satisficing(
    name: str, /, **bounds: tuple[float | None, float | None]
) -> ScalarOutcome:
    """Create a robustness function for the fraction of scenarios with acceptable performance.

    Performance is acceptable if all outcomes are within their bounds in the
    same scenario. This is also known as the domain criterion. The score is
    nan if any of the values is missing.

    Parameters
    ----------
    name : str
        name of the robustness function
    bounds : tuple
        for each outcome, the lowest and highest acceptable value. Use None if
        there is no bound.

    Returns
    -------
    ScalarOutcome
        to be maximized

    Examples
    --------
    >>> satisficing("acceptable", max_p=(None, 0.5), reliability=(0.9, None))

    """
    _check_bounds(bounds)
    return ScalarOutcome(
        name,
        kind=ScalarOutcome.MAXIMIZE,
        variable_name=list(bounds),
        function=_Satisfices(list(bounds.values())),
    )


def acceptable(
    outcomes: dict[str, np.ndarray], /, **bounds: tuple[float | None, float | None]
) -> np.ndarray:
    """Determine whether the performance in each experiment is acceptable.

    Performance is acceptable if all outcomes are within their bounds. The mean
    over the experiments of a policy is its :func:`satisficing` score.

    Parameters
    ----------
    outcomes : dict
    bounds : tuple
        for each outcome, the lowest and highest acceptable value, as in
        :func:`satisficing`

    Returns
    -------
    ndarray
        a boolean for each experiment

    Raises
    ------
    ValueError
        if the bounds are invalid, or if an outcome is unknown, is not a scalar
        or has missing values

    Examples
    --------
    >>> acceptable(outcomes, max_p=(None, 0.5), reliability=(0.9, None))

    """
    _check_bounds(bounds)
    data = []
    for name in bounds:
        if name not in outcomes:
            raise ValueError(f"unknown outcome: {name}")
        values = np.asarray(outcomes[name], dtype=float)
        if values.ndim != 1:
            raise ValueError(f"{name} is not a scalar outcome")
        if np.isnan(values).any():
            raise ValueError(
                f"{name} has missing values, so it is unknown whether these "
                "experiments are acceptable"
            )
        data.append(values)
    return _within_bounds(data, bounds.values())


def failures(
    experiments: pd.DataFrame, acceptable: np.ndarray
) -> dict[str, np.ndarray]:
    """Determine which failures another policy would have avoided.

    A failure is an experiment without acceptable performance. It is avoidable
    if at least one other policy is acceptable in the same scenario, and
    unavoidable if none of the policies is.

    Parameters
    ----------
    experiments : DataFrame
    acceptable : ndarray
        a boolean for each experiment, for example from :func:`acceptable`

    Returns
    -------
    dict
        with "avoidable" and "unavoidable", each a boolean for each experiment

    Raises
    ------
    ValueError
        if not every policy is run exactly once in every scenario, or if
        acceptable is not a boolean for each experiment

    Notes
    -----
    Like :func:`regret`, this depends on the policies that are compared: an
    unavoidable failure may be avoidable with a policy that is not included.

    """
    acceptable = np.asarray(acceptable)
    if acceptable.dtype != bool or acceptable.shape != (len(experiments),):
        raise ValueError("acceptable has to be a boolean for each experiment")

    scenario, _, _ = _design(experiments)
    possible = np.zeros(scenario.max(initial=-1) + 1, dtype=bool)
    np.logical_or.at(possible, scenario, acceptable)
    possible = possible[scenario]
    return {"avoidable": ~acceptable & possible, "unavoidable": ~possible}


def regret(
    experiments: pd.DataFrame,
    outcomes: dict[str, np.ndarray],
    objectives: Iterable[ScalarOutcome],
    baseline: str | None = None,
) -> dict[str, np.ndarray]:
    """Calculate the regret of each experiment.

    Regret is how much worse a policy performs than the best policy in the same
    scenario. Lower is better, for minimized as well as maximized outcomes.

    Parameters
    ----------
    experiments : DataFrame
    outcomes : dict
    objectives : collection of ScalarOutcome
        the outcomes to calculate regret for. Their kind has to be MINIMIZE or
        MAXIMIZE.
    baseline : str, optional
        name of a policy. If given, regret is relative to this policy instead of
        the best one, and negative if a policy performs better than the baseline.

    Returns
    -------
    dict
        the regret of each experiment, in the same form as outcomes

    Raises
    ------
    ValueError
        if not every policy is run exactly once in every scenario, if an
        objective is not minimized or maximized, is not a scalar, or is not in
        outcomes, or if the baseline is unknown

    Notes
    -----
    Regret from the best policy depends on the policies that are compared. It
    therefore can't be used in :func:`robust_optimize`, which scores policies
    one by one.

    If the outcome of a policy is missing, the best performance in that scenario
    is unknown, so the regret of all policies in that scenario is nan.

    """
    scenario, policy, policies = _design(experiments)
    if baseline is not None and baseline not in policies:
        raise ValueError(f"unknown baseline: {baseline}")

    regrets = {}
    for objective in objectives:
        name = objective.name
        if objective.kind not in (ScalarOutcome.MINIMIZE, ScalarOutcome.MAXIMIZE):
            raise ValueError(f"the kind of {name} has to be MINIMIZE or MAXIMIZE")
        if name not in outcomes:
            raise ValueError(f"unknown outcome: {name}")
        values = np.asarray(outcomes[name], dtype=float)
        if values.ndim != 1:
            raise ValueError(f"{name} is not a scalar outcome")

        # as a loss, so lower is better
        loss = values if objective.kind == ScalarOutcome.MINIMIZE else -values
        by_scenario = np.empty((scenario.max(initial=-1) + 1, len(policies)))
        by_scenario[scenario, policy] = loss
        if baseline is None:
            reference = by_scenario.min(axis=1)
        else:
            reference = by_scenario[:, list(policies).index(baseline)]
        regrets[name] = loss - reference[scenario]
    return regrets
