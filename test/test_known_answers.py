"""Tests that compare numerical results with answers that are known in advance.

These complement tests that check that code runs, or the shape of its results.
"""

import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import platypus
import pytest

from ema_workbench.analysis import (
    feature_scoring,
    prim,
    regional_sa,
    scenario_discovery_util,
)
from ema_workbench.em_framework import (
    CategoricalParameter,
    Constraint,
    FullFactorialSampler,
    IntegerParameter,
    LHSSampler,
    MonteCarloSampler,
    RealParameter,
    SobolSampler,
)
from ema_workbench.em_framework.optimization import (
    CombinedVariator,
    _evaluate_constraints,
)
from ema_workbench.em_framework.outcomes import register
from ema_workbench.util import merge_results, process_replications


@pytest.fixture(autouse=True)
def clean_register(monkeypatch):
    """Keep the names used here out of the global register of outcomes."""
    monkeypatch.setattr(register, "outcomes", {})


@pytest.fixture
def parameters():
    return [
        RealParameter("a", 0, 10),
        IntegerParameter("b", 0, 9),
        CategoricalParameter("c", ["x", "y"]),
    ]


@pytest.mark.parametrize("sampler", [LHSSampler, MonteCarloSampler, SobolSampler])
def test_samplers_are_reproducible(sampler, parameters):
    first = sampler().generate_samples(parameters, 16, rng=42).samples
    same = sampler().generate_samples(parameters, 16, rng=42).samples
    other = sampler().generate_samples(parameters, 16, rng=43).samples

    np.testing.assert_array_equal(first, same)
    assert not np.array_equal(first, other)


def test_lhs_is_stratified():
    """Each of n equally likely intervals contains exactly one sample."""
    parameters = [RealParameter("a", 0, 10), RealParameter("b", -1, 1)]
    samples = LHSSampler().generate_samples(parameters, 50, rng=1).samples

    for column, lower, width in [(0, 0, 10), (1, -1, 2)]:
        strata = np.floor((samples[:, column] - lower) / width * 50)
        assert sorted(strata) == list(range(50))


def test_full_factorial_includes_bounds():
    samples = FullFactorialSampler().generate_samples([RealParameter("a", 0, 10)], 5)
    np.testing.assert_allclose(samples.samples[:, 0], [0, 2.5, 5, 7.5, 10])


def test_process_replications_averages_over_replications():
    data = np.arange(24.0).reshape(2, 3, 4)  # experiments, replications, time

    outcomes = process_replications({"y": data})
    np.testing.assert_allclose(outcomes["y"], data.mean(axis=1))

    experiments = pd.DataFrame({"a": [1, 2]})
    _, outcomes = process_replications((experiments, {"y": data}))
    np.testing.assert_allclose(outcomes["y"], data.mean(axis=1))


def test_merge_results_keeps_rows_together():
    """The outcomes still belong to the experiment that produced them."""

    def results(values):
        values = np.array(values)
        return pd.DataFrame({"a": values}), {"y": values * 10}

    experiments, outcomes = merge_results(results([1, 2]), results([3, 4, 5]))

    assert experiments.index.tolist() == [0, 1, 2, 3, 4]
    assert experiments["a"].tolist() == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(outcomes["y"], experiments["a"] * 10)


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_random_forest_finds_the_important_feature(name):
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.random((300, 3)), columns=["a", "b", "c"])
    y = (x[name] > 0.5).astype(int).values

    scores, _ = feature_scoring.get_rf_feature_scores(x, y, nr_trees=25, random_state=1)
    assert scores.index[0] == name


def _solution(value):
    problem = platypus.Problem(1, 1)
    problem.types[:] = platypus.Real(0, 10)
    solution = platypus.Solution(problem)
    solution.variables[:] = [value]
    return solution


def test_real_mutation_goes_both_ways():
    random.seed(1)
    kind = platypus.Real(0, 10)
    values = [
        CombinedVariator().mutate_real(_solution(5.0), 0, kind).variables[0]
        for _ in range(200)
    ]
    assert min(values) >= 0
    assert max(values) <= 10
    assert 60 < sum(value > 5 for value in values) < 140


def test_real_crossover_changes_the_children():
    random.seed(1)
    kind = platypus.Real(0, 10)
    changed = 0
    for _ in range(50):
        children = CombinedVariator().crossover_real(
            _solution(2.0), _solution(8.0), 0, kind
        )
        changed += {child.variables[0] for child in children} != {2.0, 8.0}
    assert changed > 0


def test_constraint_gets_its_arguments_in_order():
    constraint = Constraint(
        "c", parameter_names="a", outcome_names="y", function=lambda a, y: a - 2 * y
    )
    assert _evaluate_constraints(pd.Series({"a": 10}), {"y": 3}, [constraint]) == [4]


def test_prim_peels_peel_alpha():
    """The first peel removes the fraction peel_alpha, on the right side."""
    x = pd.DataFrame({"a": np.linspace(0, 1, 1001)})

    for y, limit, value in [(x.a < 0.5, 1, 0.9), (x.a > 0.5, 0, 0.1)]:
        alg = prim.Prim(x, y.astype(int).values, peel_alpha=0.1)
        box = alg.find_box()
        assert box.box_lims[1].loc[limit, "a"] == pytest.approx(value, abs=0.002)
        assert box.peeling_trajectory["mass"][1] == pytest.approx(0.9, abs=0.002)


def test_prim_pastes_paste_alpha():
    """Pasting extends the box by the points closest to its limits."""
    x = pd.DataFrame({"a": np.linspace(0, 1, 1001)})
    y = ((x.a > 0.3) & (x.a < 0.7)).astype(int).values
    alg = prim.Prim(x, y, paste_alpha=0.1)
    box = prim.PrimBox(alg, alg.box_init, alg.yi)
    limits = alg.box_init.copy()
    limits["a"] = [0.4, 0.6]
    box.update(limits, np.where((x.a >= 0.4) & (x.a <= 0.6))[0])

    (_, lower), (_, upper) = alg._real_paste(box, "a", x, ["a"])
    assert lower.loc[0, "a"] == pytest.approx(0.36, abs=0.002)
    assert upper.loc[1, "a"] == pytest.approx(0.64, abs=0.002)


def test_prim_lenient1_divides_gain_by_lost_mass():
    alg = prim.Prim(pd.DataFrame({"a": [0.0, 1.0]}), np.array([0, 1]))
    y_old = np.array([0, 0, 1, 1])
    y_new = np.array([1, 1])
    assert alg._lenient1_obj_func(y_old, y_new) == pytest.approx((1 - 0.5) / 2)


def test_quasi_p_is_one_sided():
    x = pd.DataFrame({"a": np.arange(10.0)})
    y = np.array([0] * 5 + [1] * 5)
    box = pd.DataFrame({"a": [0.0, 9.0]})

    # 5 out of 5 with a chance of 0.5 each
    qp = scenario_discovery_util._calculate_quasip(x, y, box, Hbox=5, Tbox=5)
    assert qp == pytest.approx(0.5**5)


def test_discrete_ccdf_is_complement_of_cdf():
    x = np.array(["p", "p", "p", "q"])
    y = np.array([0, 0, 0, 0])

    heights = {}
    for ccdf in [False, True]:
        fig, ax = plt.subplots()
        regional_sa.plot_discrete_cdf(ax, "x", x, y, False, ccdf)
        # the other lines are the unconditioned distribution
        heights[ccdf] = np.array([line.get_ydata()[0] for line in ax.lines[::2]])
        plt.close(fig)

    np.testing.assert_allclose(heights[False] + heights[True], 1)
