"""Tests for robustness.py."""

import numpy as np
import pandas as pd
import pytest

from ema_workbench import (
    Model,
    RealParameter,
    Sample,
    ScalarOutcome,
    SequentialEvaluator,
    acceptable,
    failures,
    regret,
    robustness_scores,
    satisficing,
)

MINIMIZE = ScalarOutcome.MINIMIZE
MAXIMIZE = ScalarOutcome.MAXIMIZE
OBJECTIVES = [
    ScalarOutcome("cost", kind=MINIMIZE),
    ScalarOutcome("benefit", kind=MAXIMIZE),
]


@pytest.fixture
def results():
    """Three policies in two scenarios."""
    experiments = pd.DataFrame(
        {
            "scenario": [0, 1, 0, 1, 0, 1],
            "policy": ["c", "c", "a", "a", "b", "b"],
            "model": "m",
        }
    )
    outcomes = {
        "cost": np.array([1, 9, 3, 4, 5, 5]),
        "benefit": np.array([1.0, 9.0, 3.0, 4.0, 5.0, 5.0]),
    }
    return experiments, outcomes


def _maximum(name):
    return ScalarOutcome(name, kind=MINIMIZE, variable_name=name, function=np.max)


def test_robustness_scores(results):
    scores = robustness_scores(
        *results,
        [
            _maximum("cost"),
            satisficing("both", cost=(None, 5), benefit=(4, None)),
        ],
    )

    assert scores.index.tolist() == ["c", "a", "b"]
    assert scores["cost"].tolist() == [9, 4, 5]
    # c is cheap in one scenario and beneficial in the other, but never both
    assert scores["both"].tolist() == [0, 0.5, 1]


def test_robustness_scores_invalid(results):
    with pytest.raises(ValueError, match="unknown outcomes"):
        robustness_scores(*results, [satisficing("s", unknown=(0, 1))])
    with pytest.raises(ValueError, match="no function"):
        robustness_scores(*results, [ScalarOutcome("cost", kind=MINIMIZE)])


@pytest.mark.parametrize(
    "bounds, expected",
    [((None, 2), 2 / 3), ((2, None), 2 / 3), ((2, 2), 1 / 3)],
)
def test_satisficing(bounds, expected):
    function = satisficing("s", y=bounds)

    assert function.kind == MAXIMIZE
    assert function.function(np.array([1, 2, 3])) == pytest.approx(expected)
    assert np.isnan(function.function(np.array([1, 2, np.nan])))


def test_satisficing_invalid():
    with pytest.raises(ValueError, match="at least one"):
        satisficing("s")
    with pytest.raises(ValueError, match="no lower and no upper"):
        satisficing("s", y=(None, None))
    with pytest.raises(ValueError, match="above"):
        satisficing("s", y=(2, 1))


def test_acceptable(results):
    experiments, outcomes = results
    bounds = {"cost": (None, 5), "benefit": (4, None)}
    is_acceptable = acceptable(outcomes, **bounds)

    assert is_acceptable.dtype == bool
    assert is_acceptable.tolist() == [False, False, False, True, True, True]

    # the mean for each policy is the satisficing score
    scores = robustness_scores(experiments, outcomes, [satisficing("s", **bounds)])
    mean = pd.Series(is_acceptable).groupby(experiments["policy"]).mean()
    assert mean[scores.index].tolist() == scores["s"].tolist()


def test_acceptable_invalid():
    outcomes = {"y": np.array([1, np.nan]), "series": np.ones((2, 3))}
    with pytest.raises(ValueError, match="at least one"):
        acceptable(outcomes)
    with pytest.raises(ValueError, match="unknown outcome"):
        acceptable(outcomes, other=(0, 1))
    with pytest.raises(ValueError, match="missing values"):
        acceptable(outcomes, y=(0, 1))
    with pytest.raises(ValueError, match="scalar"):
        acceptable(outcomes, series=(0, 1))


def test_failures(results):
    experiments, _ = results
    # in scenario 0 only b is acceptable, in scenario 1 none of the policies
    is_acceptable = np.array([False, False, False, False, True, False])
    result = failures(experiments, is_acceptable)

    assert result["avoidable"].tolist() == [True, False, True, False, False, False]
    assert result["unavoidable"].tolist() == [False, True, False, True, False, True]

    order = [4, 1, 3, 0, 5, 2]
    shuffled = failures(experiments.iloc[order], is_acceptable[order])
    for name, expected in result.items():
        assert shuffled[name].tolist() == expected[order].tolist()


def test_failures_several_models(results):
    """The same scenario in another model is another future."""
    experiments, _ = results
    experiments = pd.concat([experiments, experiments.assign(model="m2")])
    result = failures(experiments, np.repeat([True, False], 6))

    assert not result["avoidable"].any()
    assert result["unavoidable"].tolist() == [False] * 6 + [True] * 6


def test_failures_invalid(results):
    experiments, _ = results
    with pytest.raises(ValueError, match="exactly once"):
        failures(experiments.iloc[1:], np.ones(5, dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        failures(experiments, np.ones(6))
    with pytest.raises(ValueError, match="boolean"):
        failures(experiments, np.ones(5, dtype=bool))


def test_regret_uses_direction(results):
    """Regret is the distance to the lowest cost and to the highest benefit."""
    regrets = regret(*results, OBJECTIVES)

    assert regrets["cost"].tolist() == [0, 5, 2, 0, 4, 1]
    assert regrets["benefit"].tolist() == [4, 0, 2, 5, 0, 4]

    scores = robustness_scores(
        results[0], regrets, [_maximum("cost"), _maximum("benefit")]
    )
    assert scores["cost"].idxmin() == "a"
    assert scores["benefit"].tolist() == [4, 5, 4]


def test_regret_order_of_experiments(results):
    experiments, outcomes = results
    order = [4, 1, 3, 0, 5, 2]
    shuffled = regret(
        experiments.iloc[order], {k: v[order] for k, v in outcomes.items()}, OBJECTIVES
    )

    for name, expected in regret(experiments, outcomes, OBJECTIVES).items():
        assert shuffled[name].tolist() == expected[order].tolist()


def test_regret_baseline(results):
    regrets = regret(*results, OBJECTIVES, baseline="a")

    assert regrets["cost"].tolist() == [-2, 5, 0, 0, 2, 1]
    assert regrets["benefit"].tolist() == [2, -5, 0, 0, -2, -1]
    with pytest.raises(ValueError, match="baseline"):
        regret(*results, OBJECTIVES, baseline="unknown")


def test_regret_several_models(results):
    """The same scenario in another model is another future."""
    experiments, outcomes = results
    experiments = pd.concat([experiments, experiments.assign(model="m2")])
    cost = np.concatenate([outcomes["cost"], outcomes["cost"] + 100])

    regrets = regret(experiments, {"cost": cost}, OBJECTIVES[:1])

    assert regrets["cost"].tolist() == [0, 5, 2, 0, 4, 1] * 2


def test_regret_missing_value(results):
    experiments, outcomes = results
    cost = outcomes["cost"].astype(float)
    cost[0] = np.nan

    regrets = regret(experiments, {"cost": cost}, OBJECTIVES[:1])

    # the best policy in the first scenario is unknown
    np.testing.assert_array_equal(regrets["cost"], [np.nan, 5, np.nan, 0, np.nan, 1])


def test_regret_invalid(results):
    experiments, outcomes = results
    incomplete = {k: v[1:] for k, v in outcomes.items()}
    with pytest.raises(ValueError, match="exactly once"):
        regret(experiments.iloc[1:], incomplete, OBJECTIVES)

    twice = {k: np.tile(v, 2) for k, v in outcomes.items()}
    with pytest.raises(ValueError, match="exactly once"):
        regret(pd.concat([experiments] * 2), twice, OBJECTIVES)

    with pytest.raises(ValueError, match="MINIMIZE or MAXIMIZE"):
        regret(experiments, outcomes, [ScalarOutcome("cost")])
    with pytest.raises(ValueError, match="unknown outcome"):
        regret(experiments, outcomes, [ScalarOutcome("other", kind=MINIMIZE)])
    with pytest.raises(ValueError, match="scalar"):
        regret(experiments, {"cost": np.ones((6, 2))}, OBJECTIVES[:1])


def test_search_and_reevaluation_agree(tmp_path):
    """robust_optimize and robustness_scores give the same scores."""

    def function(x=0.0, u=0.0):
        return {"loss": (x - u) ** 2, "total": x + u}

    model = Model("simple", function=function)
    model.levers = [RealParameter("x", 0, 1)]
    model.uncertainties = [RealParameter("u", 0, 1)]
    model.outcomes = [
        ScalarOutcome("loss", kind=MINIMIZE),
        ScalarOutcome("total", kind=MAXIMIZE),
    ]
    functions = [
        satisficing("acceptable", loss=(None, 0.1), total=(0.7, None)),
        ScalarOutcome(
            "mean_total", kind=MAXIMIZE, variable_name="total", function=np.mean
        ),
    ]
    scenarios = [Sample(f"s{i}", u=u) for i, u in enumerate(np.linspace(0, 1, 10))]

    with SequentialEvaluator(model) as evaluator:
        result, _ = evaluator.robust_optimize(
            functions,
            scenarios,
            nfe=40,
            population_size=20,
            epsilons=[0.05, 0.05],
            rng=42,
            filename="archive.tar.gz",
            directory=str(tmp_path),
        )
        policies = [Sample(f"p{i}", x=x) for i, x in enumerate(result["x"])]
        experiments, outcomes = evaluator.perform_experiments(
            scenarios=scenarios, policies=policies
        )
    scores = robustness_scores(experiments, outcomes, functions)

    assert len(scores) > 1
    np.testing.assert_allclose(scores, result[scores.columns])
