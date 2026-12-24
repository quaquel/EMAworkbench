"""Tests for convergence metrics."""

import numpy as np
import pandas as pd
import pytest

from ema_workbench import (
    EpsilonIndicatorMetric,
    GenerationalDistanceMetric,
    HypervolumeMetric,
    InvertedGenerationalDistanceMetric,
    Problem,
    RealParameter,
    ScalarOutcome,
    SpacingMetric,
    epsilon_nondominated,
)


def test_metrics():
    """Test convergence metrics."""
    # fixme currently only ensures it runs, but no further assertions
    rng = np.random.default_rng(42)

    problem = Problem(
        "uncertainties",
        [RealParameter(entry, 0, 1) for entry in "abcd"],
        [
            ScalarOutcome("x", kind=ScalarOutcome.MAXIMIZE),
            ScalarOutcome("y", kind=ScalarOutcome.MAXIMIZE),
        ],
    )
    columns = list("abcdxy")

    solutions = [
        pd.DataFrame(rng.random((100, 6)), columns=columns),
        pd.DataFrame(rng.random((100, 6)), columns=columns),
        pd.DataFrame(rng.random((100, 6)), columns=columns),
    ]
    reference_set = epsilon_nondominated(solutions, [0.01, 0.01], problem)

    archive = pd.DataFrame(rng.random((100, 6)), columns=columns)

    hv = HypervolumeMetric(reference_set, problem)
    hv.calculate(archive)

    sm = SpacingMetric(reference_set, problem)
    sm.calculate(archive)

    gd = GenerationalDistanceMetric(reference_set, problem)
    gd.calculate(archive)

    igd = InvertedGenerationalDistanceMetric(reference_set, problem)
    igd.calculate(archive)

    ei = EpsilonIndicatorMetric(reference_set, problem)
    ei.calculate(archive)


@pytest.mark.parametrize("x_sign", [1, -1])
@pytest.mark.parametrize("y_sign", [1, -1])
def test_metrics_with_maximized_objectives(x_sign, y_sign):
    """Flipping both the sign and the direction of an objective changes nothing."""
    signs = [x_sign, y_sign]
    outcomes = [
        ScalarOutcome(
            name, kind=ScalarOutcome.MINIMIZE if sign == 1 else ScalarOutcome.MAXIMIZE
        )
        for name, sign in zip("xy", signs)
    ]
    problem = Problem("levers", [RealParameter("a", 0, 1)], outcomes)

    def make_archive(*points):
        archive = pd.DataFrame(points, columns=["x", "y"], dtype=float) * signs
        return archive.assign(a=0.5)

    reference_set = make_archive((0, 1), (0.5, 0.5), (1, 0))

    archive = make_archive((0.1, 1.2), (0.5, 0.75), (1, 0.4))
    metric = EpsilonIndicatorMetric(reference_set, problem)
    assert metric.calculate(archive) == pytest.approx(0.4)

    # the first solution is outside the range of the reference set
    archive = make_archive((0.2, 1.5), (0.5, 0.5))
    bounds = {"minimum": np.minimum(0, signs), "maximum": np.maximum(0, signs)}
    for kwargs in ({}, bounds):
        metric = HypervolumeMetric(reference_set, problem, **kwargs)
        assert metric.calculate(archive) == pytest.approx(0.25)
