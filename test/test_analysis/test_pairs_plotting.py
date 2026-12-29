"""Created on Mar 13, 2012

.. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ema_workbench.analysis.pairs_plotting import (
    pairs_density,
    pairs_lines,
    pairs_scatter,
)
from test import utilities


def test_pairs_lines():
    experiments, outcomes = utilities.load_eng_trans_data()
    pairs_lines(experiments, outcomes)

    pairs_lines(experiments, outcomes, group_by="policy")
    plt.draw()
    plt.close("all")


def test_pairs_density():
    experiments, outcomes = utilities.load_eng_trans_data()
    pairs_density(experiments, outcomes)
    plt.draw()

    pairs_density(experiments, outcomes, colormap="binary")
    plt.draw()

    pairs_density(
        experiments, outcomes, group_by="policy", grouping_specifiers=["no policy"]
    )
    plt.draw()
    plt.close("all")


def test_pairs_scatter():
    experiments, outcomes = utilities.load_eng_trans_data()

    pairs_scatter(experiments, outcomes)

    pairs_scatter(
        experiments,
        outcomes,
        group_by="policy",
        grouping_specifiers="basic policy",
        legend=False,
    )

    pairs_scatter(
        experiments,
        outcomes,
        group_by="policy",
        grouping_specifiers=["no policy", "adaptive policy"],
    )
    plt.draw()
    plt.close("all")


@pytest.mark.parametrize("group_by", [None, "policy"])
@pytest.mark.parametrize("point_in_time, index", [(0, 0), (20, 2), (-1, -1)])
def test_point_in_time(point_in_time, index, group_by):
    """Regression test: point_in_time=0 is the first time step, not all of them."""
    experiments = pd.DataFrame({"policy": pd.Categorical(["a", "b"] * 5)})
    values = np.random.default_rng(42).random((10, 4))
    outcomes = {"TIME": np.tile([0, 10, 20, 30], (10, 1)), "x": values, "y": -values}

    _, axes = pairs_scatter(
        experiments, outcomes, group_by=group_by, point_in_time=point_in_time
    )
    points = np.concatenate([c.get_offsets() for c in axes["y", "x"].collections])
    np.testing.assert_allclose(np.sort(points[:, 0]), np.sort(values[:, index]))
    plt.close("all")


def test_point_in_time_not_available():
    experiments = pd.DataFrame({"policy": ["a", "b"]})
    values = np.ones((2, 4))
    outcomes = {"TIME": np.tile([0, 10, 20, 30], (2, 1)), "x": values, "y": values}
    with pytest.raises(ValueError, match="point_in_time"):
        pairs_scatter(experiments, outcomes, point_in_time=15)


if __name__ == "__main__":
    test_pairs_lines()
    test_pairs_density()
    test_pairs_scatter()
