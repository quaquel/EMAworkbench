"""Created on 22 jul. 2012

.. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>
"""

import unittest
import unittest.mock as mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ema_workbench.analysis import plotting_util
from ema_workbench.analysis.b_and_w_plotting import set_fig_to_bw
from ema_workbench.analysis.plotting import (
    envelopes,
    kde_over_time,
    lines,
    multiple_densities,
)
from ema_workbench.analysis.plotting_util import (
    Density,
    PlotType,
    filter_scalar_outcomes,
    get_color,
    group_results,
    make_continuous_grouping_specifiers,
)
from ema_workbench.util.ema_exceptions import EMAError
from test import utilities

# from ema_workbench.em_framework.outcomes import ScalarOutcome, ArrayOutcome


# don't run these tests using nosetest
# __test__ = False


class TestPlotting(unittest.TestCase):
    def test_make_continuous_grouping_specifiers(self):
        n_groups = 10
        array = np.linspace(0, 100, 50)
        categories = make_continuous_grouping_specifiers(array, nr_of_groups=n_groups)

        limits = np.linspace(0, 100, n_groups + 1)

        for i, entry in enumerate(categories):
            a = tuple(limits[i : i + 2])
            self.assertEqual(entry, a)

    def test_group_by_without_grouping_specifiers(self):
        """Regression test: grouping without explicit grouping specifiers.

        Previously, grouping by a numeric column raised a TypeError, and a
        column with strings or booleans was handled as if it was numeric.
        """
        import pandas as pd

        from ema_workbench.analysis.plotting_util import prepare_data

        rng = np.random.default_rng(42)
        n = 100
        experiments = pd.DataFrame(
            {
                "real": rng.random(n),
                "integer": rng.integers(0, 10, n),
                "category": pd.Categorical(rng.choice(["p", "q", "r"], n)),
                "text": rng.choice(["u", "v"], n),
                "flag": rng.random(n) > 0.5,
            }
        )
        outcomes = {"a": rng.random((n, 20)), "b": rng.random((n, 20))}

        for column, n_groups in [
            ("real", 5),
            ("integer", 5),
            ("category", 3),
            ("text", 2),
            ("flag", 2),
        ]:
            _, grouped, _, _, labels = prepare_data(
                experiments, None, outcomes, group_by=column
            )
            self.assertEqual(len(labels), n_groups)
            self.assertEqual(len(grouped), n_groups)
            # every experiment is in exactly one group
            self.assertEqual(sum(group["a"].shape[0] for group in grouped.values()), n)

            lines(experiments, outcomes, group_by=column)
            envelopes(experiments, outcomes, group_by=column, density=Density.KDE)
            plt.close("all")

    def test_filter_scalar_outcomes(self):
        outcomes = {}
        for entry in ["a", "b", "c"]:
            outcomes[entry] = np.random.rand(10, 100)
        for entry in ["d", "e", "f"]:
            outcomes[entry] = np.random.rand(10)
        outcomes = filter_scalar_outcomes(outcomes)

        for entry in ["a", "b", "c"]:
            self.assertIn(entry, outcomes.keys())

    def test_boxenplot_with_groups_of_different_size(self):
        """Regression test: boxenplot density with groups that differ in size.

        Previously, this raised a ValueError because the groups were put in a
        DataFrame with one column for each group.
        """
        import pandas as pd

        rng = np.random.default_rng(42)
        n = 100
        experiments = pd.DataFrame(
            {"category": pd.Categorical(["p"] * 50 + ["q"] * 30 + ["r"] * 20)}
        )
        outcomes = {"a": rng.random((n, 20)), "b": rng.random((n, 20))}

        for plot_function in (lines, envelopes):
            plot_function(
                experiments, outcomes, group_by="category", density=Density.BOXENPLOT
            )
            plot_function(experiments, outcomes, density=Density.BOXENPLOT)
            plt.close("all")

    def test_group_results(self):
        results = utilities.load_eng_trans_data()
        experiments, outcomes = results

        # test indices
        groups = {
            "set1": np.arange(0, 11),
            "set2": np.arange(11, 25),
            "set3": np.arange(25, experiments.shape[0]),
        }
        groups = group_results(
            experiments,
            outcomes,
            group_by="index",
            grouping_specifiers=groups.values(),
            grouping_labels=groups.keys(),
        )
        total_data = 0
        for value in groups.values():
            total_data += value[0].shape[0]
        print(experiments.shape[0], total_data)

        # test continuous parameter type
        array = experiments["average_planning_and_construction_period_T1"]
        grouping_specifiers = make_continuous_grouping_specifiers(array, nr_of_groups=5)
        groups = group_results(
            experiments,
            outcomes,
            group_by="average_planning_and_construction_period_T1",
            grouping_specifiers=grouping_specifiers,
            grouping_labels=[str(entry) for entry in grouping_specifiers],
        )
        total_data = 0
        for value in groups.values():
            total_data += value[0].shape[0]
        print(experiments.shape[0], total_data)

        # test integer type
        array = experiments["seed_PR_T1"]
        grouping_specifiers = make_continuous_grouping_specifiers(
            array, nr_of_groups=10
        )
        groups = group_results(
            experiments,
            outcomes,
            group_by="seed_PR_T1",
            grouping_specifiers=grouping_specifiers,
            grouping_labels=[str(entry) for entry in grouping_specifiers],
        )
        total_data = 0
        for value in groups.values():
            total_data += value[0].shape[0]
        print(experiments.shape[0], total_data)

        # test categorical type
        grouping_specifiers = set(experiments["policy"])
        groups = group_results(
            experiments,
            outcomes,
            group_by="policy",
            grouping_specifiers=grouping_specifiers,
            grouping_labels=[str(entry) for entry in grouping_specifiers],
        )
        total_data = 0
        for value in groups.values():
            total_data += value[0].shape[0]
        print(experiments.shape[0], total_data)

    def test_lines(self):
        experiments, outcomes = utilities.load_eng_trans_data()

        lines(
            experiments,
            outcomes,
            outcomes_to_show="total_fraction_new_technologies",
            experiments_to_show=np.arange(0, 600, 20),
            group_by="policy",
            grouping_specifiers="basic policy",
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 2),
            group_by="policy",
            density=Density.HIST,
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 2),
            group_by="policy",
            density=Density.KDE,
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 2),
            group_by="policy",
            density=Density.BOXPLOT,
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 2),
            group_by="policy",
            density=Density.VIOLIN,
        )
        lines(
            experiments,
            outcomes,
            group_by="index",
            grouping_specifiers={"blaat": np.arange(1, 100, 2)},
            density=Density.KDE,
        )

        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.KDE,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.HIST,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.BOXPLOT,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.VIOLIN,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
        )

        plt.draw()
        plt.close("all")

        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.KDE,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
            log=True,
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.HIST,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
            log=True,
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.BOXPLOT,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
            log=True,
        )
        lines(
            experiments,
            outcomes,
            experiments_to_show=np.arange(0, 600, 30),
            group_by="policy",
            density=Density.VIOLIN,
            show_envelope=True,
            grouping_specifiers=["no policy", "adaptive policy"],
            log=True,
        )

        plt.draw()
        plt.close("all")

        set_fig_to_bw(
            lines(
                experiments,
                outcomes,
                experiments_to_show=np.arange(0, 600, 20),
                group_by="policy",
                density=Density.KDE,
            )[0]
        )

        new_outcomes = {}
        for key, value in outcomes.items():
            new_outcomes[key] = value[0:20, :]
        experiments = experiments[0:20]

        # no grouping, with density
        set_fig_to_bw(lines(experiments, new_outcomes, density=Density.KDE)[0])
        set_fig_to_bw(lines(experiments, new_outcomes, density=Density.HIST)[0])
        set_fig_to_bw(lines(experiments, new_outcomes, density=Density.BOXPLOT)[0])
        set_fig_to_bw(lines(experiments, new_outcomes, density=Density.VIOLIN)[0])

        # grouping and density
        set_fig_to_bw(
            lines(experiments, new_outcomes, group_by="policy", density=Density.KDE)[0]
        )

        # grouping, density as histograms
        # grouping and density
        set_fig_to_bw(
            lines(
                experiments,
                new_outcomes,
                group_by="policy",
                density=Density.HIST,
                legend=False,
            )[0]
        )

        plt.draw()
        plt.close("all")

    def test_envelopes(self):
        # TODO:: should iterate over the density enum to automatically
        # test all defined densities

        experiments, outcomes = utilities.load_eng_trans_data()

        # testing titles
        envelopes(experiments, outcomes, density=None, titles=None)
        envelopes(experiments, outcomes, density=None, titles={})
        envelopes(
            experiments,
            outcomes,
            density=None,
            titles={"total_fraction_new_technologies": "a"},
        )

        plt.draw()
        plt.close("all")

        # testing ylabels
        envelopes(experiments, outcomes, density=None, ylabels=None)
        envelopes(experiments, outcomes, density=None, ylabels={})
        envelopes(
            experiments,
            outcomes,
            density=None,
            ylabels={"total_fraction_new_technologies": "a"},
        )

        plt.draw()
        plt.close("all")

        # no grouping no density
        envelopes(experiments, outcomes, titles=None)
        set_fig_to_bw(envelopes(experiments, outcomes, density=None)[0])

        plt.draw()
        plt.close("all")

        # no grouping, with density
        envelopes(experiments, outcomes, density=Density.KDE)
        envelopes(experiments, outcomes, density=Density.HIST)
        envelopes(experiments, outcomes, density=Density.BOXPLOT)
        envelopes(experiments, outcomes, density=Density.VIOLIN)
        envelopes(experiments, outcomes, density=Density.BOXENPLOT)

        with self.assertRaises(EMAError):
            envelopes(experiments, outcomes, density="undefined")

        set_fig_to_bw(envelopes(experiments, outcomes, density=Density.VIOLIN)[0])

        plt.draw()
        plt.close("all")

        # grouping and density kde
        envelopes(experiments, outcomes, group_by="policy", density=Density.VIOLIN)
        envelopes(experiments, outcomes, group_by="policy", density=Density.BOXPLOT)
        envelopes(
            experiments,
            outcomes,
            group_by="policy",
            density=Density.KDE,
            grouping_specifiers=["no policy", "adaptive policy"],
        )
        envelopes(
            experiments,
            outcomes,
            group_by="policy",
            density=Density.BOXPLOT,
            grouping_specifiers=["no policy", "adaptive policy"],
        )
        envelopes(experiments, outcomes, group_by="policy", density=Density.KDE)
        envelopes(experiments, outcomes, group_by="policy", density=Density.BOXENPLOT)

        plt.draw()
        plt.close("all")

        envelopes(experiments, outcomes, group_by="policy", density=Density.VIOLIN)
        envelopes(experiments, outcomes, group_by="policy", density=Density.BOXPLOT)
        envelopes(experiments, outcomes, group_by="policy", density=Density.KDE)
        envelopes(experiments, outcomes, group_by="policy", density=Density.HIST)

        plt.draw()
        plt.close("all")

        envelopes(
            experiments, outcomes, group_by="policy", density=Density.VIOLIN, log=True
        )
        envelopes(
            experiments, outcomes, group_by="policy", density=Density.BOXPLOT, log=True
        )
        envelopes(
            experiments, outcomes, group_by="policy", density=Density.KDE, log=True
        )
        envelopes(
            experiments, outcomes, group_by="policy", density=Density.HIST, log=True
        )
        envelopes(
            experiments,
            outcomes,
            group_by="policy",
            density=Density.BOXENPLOT,
            log=True,
        )

        plt.draw()
        plt.close("all")

        # grouping and density hist
        envelopes(experiments, outcomes, group_by="policy", density=Density.HIST)
        envelopes(experiments, outcomes, group_by="policy", density=Density.HIST)

        set_fig_to_bw(
            envelopes(experiments, outcomes, group_by="policy", density=Density.KDE)[0]
        )

        # grouping and density
        envelopes(
            experiments, outcomes, group_by="policy", density=Density.KDE, fill=True
        )
        set_fig_to_bw(
            envelopes(
                experiments, outcomes, group_by="policy", density=Density.KDE, fill=True
            )[0]
        )

        plt.draw()
        plt.close("all")

    def test_kde_over_time(self):
        experiments, outcomes = utilities.load_eng_trans_data()

        kde_over_time(experiments, outcomes, log=False)
        kde_over_time(experiments, outcomes, log=True)
        kde_over_time(
            experiments,
            outcomes,
            group_by="policy",
            grouping_specifiers=["no policy", "adaptive policy"],
        )
        plt.draw()
        plt.close("all")

    def test_multiple_densities(self):
        experiments, outcomes = utilities.load_eng_trans_data()
        ooi = "total_fraction_new_technologies"

        multiple_densities(
            experiments, outcomes, group_by="policy", points_in_time=[2010]
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2100],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2050, 2100],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2050, 2080],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2100],
        )

        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.KDE,
            experiments_to_show=[1, 2, 10],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.HIST,
            experiments_to_show=[1, 2, 10],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.BOXPLOT,
            experiments_to_show=[1, 2, 10],
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.VIOLIN,
            experiments_to_show=[1, 2, 10],
        )

        plt.draw()
        plt.close("all")

        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.KDE,
            experiments_to_show=[1, 2, 10],
            log=True,
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.HIST,
            experiments_to_show=[1, 2, 10],
            log=True,
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.BOXPLOT,
            experiments_to_show=[1, 2, 10],
            log=True,
        )
        multiple_densities(
            experiments,
            outcomes,
            outcomes_to_show=ooi,
            group_by="policy",
            points_in_time=[2010, 2020, 2040, 2060, 2080, 2100],
            plot_type=PlotType.ENV_LIN,
            density=Density.VIOLIN,
            experiments_to_show=[1, 2, 10],
            log=True,
        )

        plt.draw()
        plt.close("all")


def _make_time_series():
    """Three policies, with 0, 1, and 2 as the only values of their outcome."""
    policies = np.repeat(["a", "b", "c"], 10)
    experiments = pd.DataFrame(
        {
            "real": np.linspace(0, 1, 30),
            "lever": np.tile([0, 1], 15),
            "policy": pd.Categorical(policies),
        }
    )
    y = np.repeat([0.0, 1.0, 2.0], 10)[:, np.newaxis] * np.ones((1, 5))
    outcomes = {"TIME": np.tile(np.arange(5), (30, 1)), "y": y}
    return experiments, outcomes


@pytest.mark.parametrize("plot_type", [PlotType.LINES, PlotType.ENV_LIN])
def test_multiple_densities_lines_have_group_color(plot_type):
    """Regression test: lines have the color of their group in the legend."""
    experiments, outcomes = _make_time_series()
    _, axes = multiple_densities(
        experiments,
        outcomes,
        outcomes_to_show="y",
        points_in_time=[2],
        group_by="policy",
        density=Density.HIST,
        plot_type=plot_type,
    )
    # the dashed line shows the point in time
    lines_ = [
        line for line in axes["y"]["main plot"].get_lines() if line.get_ls() == "-"
    ]
    assert len(lines_) >= 30
    for line in lines_:
        assert line.get_color() == get_color(int(line.get_ydata()[0]))
    plt.close("all")


def test_lines_with_envelope_groups_of_subset():
    """Regression test: groups do not depend on the experiments that are shown."""
    experiments, outcomes = _make_time_series()

    # no experiments with policy a
    _, axes = lines(
        experiments,
        outcomes,
        group_by="policy",
        show_envelope=True,
        experiments_to_show=np.arange(10, 30),
    )
    ax = axes["y"]
    legend = [text.get_text() for text in ax.get_legend().get_texts()]
    assert legend == ["a", "b", "c"]
    assert len(ax.collections) == 3  # the envelopes
    assert len(ax.get_lines()) == 20
    for line in ax.get_lines():
        assert line.get_color() == get_color(int(line.get_ydata()[0]))

    # previously a KeyError, because the subset has other intervals
    _, axes = lines(
        experiments,
        outcomes,
        group_by="real",
        show_envelope=True,
        experiments_to_show=np.arange(10),
    )
    assert len(axes["y"].collections) == 5
    assert len(axes["y"].get_lines()) == 10
    plt.close("all")


@pytest.mark.parametrize("density", list(Density))
@pytest.mark.parametrize("group_by", [None, "policy"])
def test_envelopes_with_missing_values(density, group_by):
    """Regression test: a failed experiment does not hide the envelope."""
    experiments, outcomes = _make_time_series()
    rng = np.random.default_rng(42)
    outcomes["y"] = outcomes["y"] + rng.random((30, 5))
    expected = outcomes["y"][1:].max(axis=0)
    if group_by:
        expected = outcomes["y"][1:10].max(axis=0)
    outcomes["y"][0] = np.nan

    with mock.patch.object(plotting_util, "_logger") as logger:
        _, axes = envelopes(experiments, outcomes, group_by=group_by, density=density)
    logger.warning.assert_called_once()
    np.testing.assert_allclose(axes["y"].get_lines()[1].get_ydata(), expected)
    plt.close("all")


def test_group_by_numeric_column_with_empty_intervals():
    """Regression test: no groups without experiments."""
    experiments, outcomes = _make_time_series()

    # integers with few values have one group for each value
    _, axes = envelopes(experiments, outcomes, group_by="lever")
    legend = [text.get_text() for text in axes["y"].get_legend().get_texts()]
    assert legend == ["0", "1"]

    # other columns are split into intervals, without the empty ones
    experiments["skewed"] = np.where(experiments["real"] > 0.9, 100.0, 1.0)
    _, grouped, _, _, labels = plotting_util.prepare_data(
        experiments, None, outcomes, group_by="skewed"
    )
    assert len(labels) == 2
    assert sum(len(group["y"]) for group in grouped.values()) == 30
    plt.close("all")


if __name__ == "__main__":
    suite = unittest.TestSuite()
    # suite.addTest(TestPlotting("test_make_continuous_grouping_specifiers"))
    # suite.addTest(TestPlotting("test_filter_scalar_outcomes"))
    # suite.addTest(TestPlotting("test_group_results"))
    suite.addTest(TestPlotting("test_lines"))
    # suite.addTest(TestPlotting("test_envelopes"))
    # suite.addTest(TestPlotting("test_kde_over_time"))
    # suite.addTest(TestPlotting("test_multiple_densities"))
    runner = unittest.TextTestRunner()
    runner.run(suite)

    # unittest.main()
