"""Created on 15 Aug 2019

@author: jhkwakkel
"""

import unittest

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from ema_workbench.analysis.parcoords import ParallelAxes, get_limits


class TestParcoords(unittest.TestCase):
    def test_parallelaxis(self):
        x = pd.DataFrame(
            [[0.1, 0, {"a", "b"}], [1.0, 9, {"a", "b"}]], columns=["a", "b", "c"]
        )

        axes = ParallelAxes(x)

        self.assertEqual(2, len(axes.axes))

    def test_invert_axis(self):
        x = pd.DataFrame(
            [[0.1, 0, {"a", "b"}], [1.0, 9, {"a", "b"}]], columns=["a", "b", "c"]
        )

        axes = ParallelAxes(x)

        axes.invert_axis("a")
        self.assertEqual(axes.flipped_axes, {"a"})

        axes.invert_axis("a")
        self.assertEqual(axes.flipped_axes, set())

        axes.invert_axis("c")
        self.assertEqual(axes.flipped_axes, {"c"})

        axes.invert_axis("c")
        self.assertEqual(axes.flipped_axes, set())

        axes.invert_axis(["a", "b"])
        self.assertEqual(axes.flipped_axes, {"a", "b"})

    def test_plot(self):
        x = pd.DataFrame(
            [
                [0.1, 0, "a"],
                [0.2, 1, "b"],
                [0.3, 2, "a"],
                [0.4, 3, "b"],
                [0.5, 4, "a"],
                [0.6, 5, "a"],
                [0.7, 6, "b"],
                [0.8, 7, "a"],
                [0.9, 8, "b"],
                [1.0, 9, "a"],
            ],
            columns=["a", "b", "c"],
        )

        limits = get_limits(x)

        axes = ParallelAxes(limits)

        for _, row in x.iterrows():
            axes.plot(row.to_frame().T)
        plt.draw()

        axes = ParallelAxes(limits)
        axes.invert_axis("a")
        for _, row in x.iterrows():
            axes.plot(row.to_frame().T)
        plt.draw()

        axes = ParallelAxes(limits)
        axes.invert_axis("c")
        for _, row in x.iterrows():
            axes.plot(row.to_frame().T)
        plt.draw()

        axes = ParallelAxes(limits)
        for _, row in x.iterrows():
            axes.plot(row.to_frame().T)
        axes.invert_axis("c")
        plt.draw()

        axes = ParallelAxes(limits)
        for i, row in x.iterrows():
            axes.plot(row.to_frame().T, label=str(i))
        axes.legend()
        plt.draw()

    def test_get_limits(self):
        # heterogeneous without NAN
        x = pd.DataFrame(
            [
                [0.1, 0, "a"],
                [0.2, 1, "b"],
                [0.3, 2, "a"],
                [0.4, 3, "b"],
                [0.5, 4, "a"],
                [0.6, 5, "a"],
                [0.7, 6, "b"],
                [0.8, 7, "a"],
                [0.9, 8, "b"],
                [1.0, 9, "a"],
            ],
            columns=["a", "b", "c"],
        )

        limits = get_limits(x)

        self.assertEqual(limits["a"][0], 0.1)
        self.assertEqual(limits["a"][1], 1.0)
        self.assertEqual(limits["b"][0], 0)
        self.assertEqual(limits["b"][1], 9)
        self.assertEqual(limits["c"][0], {"a", "b"})
        self.assertEqual(limits["c"][1], {"a", "b"})


def test_order_of_categories():
    """Regression test: the order of the categories is always the same.

    Previously, it was the order of a set, which differs between sessions.
    """
    categories = list("hgfedcba")
    x = pd.DataFrame({"a": range(8), "b": categories})
    axes = ParallelAxes(get_limits(x))
    assert list(axes.recoding["b"].categories) == sorted(categories)

    # an order chosen by the user is kept
    limits = pd.DataFrame({"a": [0, 7], "b": [categories, categories]})
    axes = ParallelAxes(limits)
    assert list(axes.recoding["b"].categories) == categories

    # categories that can't be compared
    limits = pd.DataFrame({"a": [0, 7], "b": [{"x", 1}, {"x", 1}]})
    axes = ParallelAxes(limits)
    assert list(axes.recoding["b"].categories) == [1, "x"]
    plt.close("all")


def test_categorical_column():
    """Regression test: categorical columns, as returned by load_results."""
    dtype = pd.CategoricalDtype(["low", "medium", "high", "unused"])
    x = pd.DataFrame({"a": range(3), "b": ["high", "low", "medium"]})
    x["b"] = x["b"].astype(dtype)

    limits = get_limits(x)
    assert limits["b"][0] == ["low", "medium", "high"]

    axes = ParallelAxes(limits)
    axes.plot(x)
    ends = [line.get_ydata()[1] for line in axes.axes[0].get_lines()]
    assert ends == [1, 0, 0.5]
    plt.close("all")


def test_style_is_not_changed():
    """Regression test: the style of other figures stays the same."""
    with mpl.rc_context():
        mpl.rcdefaults()
        before = dict(mpl.rcParams)
        ParallelAxes(pd.DataFrame({"a": [0, 1], "b": [0, 1]}))
        assert dict(mpl.rcParams) == before
    plt.close("all")


if __name__ == "__main__":
    unittest.main()
