"""Tests for Prim."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ema_workbench.analysis import prim
from ema_workbench.analysis.prim import PrimBox
from ema_workbench.util import EMAError
from test import utilities

# Created on Mar 13, 2012
#
# .. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>


def flu_classify(data):
    """Helper function for test data."""
    # get the output for deceased population
    result = data["deceased_population_region_1"]

    # make an empty array of length equal to number of cases
    classes = np.zeros(result.shape[0])

    # if deceased population is higher then 1.000.000 people, classify as 1
    classes[result[:, -1] > 1000000] = 1

    return classes


class TestPrimBox:
    """Test for prim box."""

    def test_init(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([0, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        assert box.peeling_trajectory.shape == (1, 8)

        with pytest.raises(ValueError):
            x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
            y = np.array([[0, 0], [0, 0], [0, 0]])
            prim.Prim(x, y)
        with pytest.raises(ValueError):
            x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
            y = np.array([0, 0])
            prim.Prim(x, y)

    def test_select(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([1, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        new_box_lim = pd.DataFrame([(0, 1, 1), (2, 5, 6)], columns=["a", "b", "c"])
        indices = np.array([0, 1], dtype=int)
        box.update(new_box_lim, indices)

        box.select(0)
        assert np.all(box.yi == prim_obj.yi)

    def test_select_negative_index(self):
        """Regression test: selecting a box with a negative index.

        Previously, the box limits were updated, but accessing coverage,
        density, or inspecting the box raised a KeyError.
        """
        rng = np.random.default_rng(42)
        n = 1000
        x = pd.DataFrame({"a": rng.random(n), "b": rng.random(n), "c": rng.random(n)})
        y = ((x.a > 0.6) & (x.b < 0.4)).values

        box = prim.Prim(x, y).find_box()
        n_boxes = len(box.peeling_trajectory)

        box.select(-1)
        assert box.coverage == box.peeling_trajectory["coverage"].iloc[-1]
        assert box.density == box.peeling_trajectory["density"].iloc[-1]
        assert box.box_lim.equals(box.box_lims[-1])

        box.select(-3)
        assert box._cur_box == n_boxes - 3
        assert box.coverage == box.peeling_trajectory["coverage"].iloc[-3]
        box.inspect()

        with pytest.raises(IndexError):
            box.select(n_boxes)
        with pytest.raises(IndexError):
            box.select(-n_boxes - 1)
        assert box._cur_box == n_boxes - 3

    def test_inspect(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([1, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        new_box_lim = pd.DataFrame([(0, 1, 1), (2, 5, 6)], columns=["a", "b", "c"])
        indices = np.array([0, 1], dtype=int)
        box.update(new_box_lim, indices)

        box.inspect(1)
        box.inspect()
        box.inspect(style="graph")
        box.inspect(style="data")

        box.inspect([0, 1])

        _fig, axes = plt.subplots(2)
        box.inspect([0, 1], ax=axes, style="graph")

        _fig, ax = plt.subplots()
        box.inspect(0, ax=ax, style="graph")

        with pytest.raises(ValueError):
            _fig, axes = plt.subplots(3)
            box.inspect([0, 1], ax=axes, style="graph")
        with pytest.raises(ValueError):
            box.inspect(style="some unknown style")
        with pytest.raises(TypeError):
            box.inspect([0, "a"])

    def test_show_ppt(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([1, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        cols = ["mean", "mass", "coverage", "density", "res_dim"]
        data = np.zeros((100, 5))
        data[:, 0:4] = np.random.rand(100, 4)
        data[:, 4] = np.random.randint(0, 5, size=(100,))
        box.peeling_trajectory = pd.DataFrame(data, columns=cols)

        box.show_ppt()

    def test_show_tradeoff(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([1, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        cols = ["mean", "mass", "coverage", "density", "res_dim"]
        data = np.zeros((100, 5))
        data[:, 0:4] = np.random.rand(100, 4)
        data[:, 4] = np.random.randint(0, 5, size=(100,))
        box.peeling_trajectory = pd.DataFrame(data, columns=cols)

        box.show_tradeoff()

    def test_update(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([1, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        new_box_lim = pd.DataFrame([(0, 1, 1), (2, 5, 6)], columns=["a", "b", "c"])
        indices = np.array([0, 1], dtype=int)
        box.update(new_box_lim, indices)

        assert box.peeling_trajectory["mean"][1] == 1
        assert box.peeling_trajectory["coverage"][1] == 1
        assert box.peeling_trajectory["density"][1] == 1
        assert box.peeling_trajectory["res_dim"][1] == 1
        assert box.peeling_trajectory["mass"][1] == 2 / 3

    def test_drop_restriction(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([1, 1, 0])

        prim_obj = prim.Prim(x, y)
        box = PrimBox(prim_obj, prim_obj.box_init, prim_obj.yi)

        new_box_lim = pd.DataFrame([(0, 1, 1), (2, 2, 6)], columns=["a", "b", "c"])
        indices = np.array([0, 1], dtype=int)
        box.update(new_box_lim, indices)

        box.drop_restriction("b")

        correct_box_lims = pd.DataFrame([(0, 1, 1), (2, 5, 6)], columns=["a", "b", "c"])
        box_lims = box.box_lims[-1]
        names = box_lims.columns
        for entry in names:
            lim_correct = correct_box_lims[entry]
            lim_box = box_lims[entry]
            for i in range(len(lim_correct)):
                assert lim_correct[i] == lim_box[i]

        assert box.peeling_trajectory["mean"][2] == 1
        assert box.peeling_trajectory["coverage"][2] == 1
        assert box.peeling_trajectory["density"][2] == 1
        assert box.peeling_trajectory["res_dim"][2] == 1
        assert box.peeling_trajectory["mass"][2] == 2 / 3

    def test_calculate_quasi_p(self):
        pass

    def test_resample(self):
        experiments, outcomes = utilities.load_flu_data()
        y = flu_classify(outcomes)

        alg = prim.Prim(experiments, y)
        box = alg.find_box()

        box.resample()

    def test_resample_cache(self):
        """Regression test: the cache of resampled boxes.

        Previously, the cached boxes were reused regardless of the settings,
        so calling resample again with fewer iterations resulted in scores
        above 100 percent, and a different p or rng was ignored.
        """
        rng = np.random.default_rng(42)
        n = 1000
        x = pd.DataFrame({"a": rng.random(n), "b": rng.random(n), "c": rng.random(n)})
        y = ((x.a > 0.6) & (x.b < 0.4)).values

        box = prim.Prim(x, y).find_box()

        def check(scores):
            assert scores.max().max() <= 100.0 + 1e-9
            assert scores.loc["a"].max() > 99

        # same settings without an explicit rng reuse the resampled boxes,
        # also for another candidate box
        check(box.resample(iterations=6))
        cached = list(box._resampled)
        assert len(cached) == 6
        box.resample(iterations=6, i=len(box.peeling_trajectory) - 2)
        assert box._resampled == cached

        # different settings result in new resampled boxes
        check(box.resample(iterations=3))
        assert len(box._resampled) == 3
        assert not set(map(id, box._resampled)) & set(map(id, cached))

        cached = list(box._resampled)
        box.resample(iterations=3, p=0.8)
        assert len(box._resampled) == 3
        assert not set(map(id, box._resampled)) & set(map(id, cached))

        # an explicit rng always results in new resampled boxes, and is
        # reproducible
        cached = list(box._resampled)
        first = box.resample(iterations=4, rng=42)
        assert not set(map(id, box._resampled)) & set(map(id, cached))
        cached = list(box._resampled)
        second = box.resample(iterations=4, rng=42)
        assert not set(map(id, box._resampled)) & set(map(id, cached))
        pd.testing.assert_frame_equal(first, second)
        check(second)

    def test_show_pairs_scatter(self):
        experiments, outcomes = utilities.load_flu_data()
        y = flu_classify(outcomes)

        experiments = experiments.iloc[::2]
        y = y[::2]

        alg = prim.Prim(experiments, y)
        box = alg.find_box()

        box.show_pairs_scatter(i=10)
        plt.draw()
        box.show_pairs_scatter(diag="cdf", upper="hist")
        plt.draw()
        box.show_pairs_scatter(diag="cdf", upper="contour")
        plt.draw()
        grid = box.show_pairs_scatter(
            dims=["normal_contact_rate_region_1", "infection_ratio_region_1"]
        )
        plt.draw()
        assert grid.axes.shape == (2, 2)

        with pytest.raises(ValueError):
            box.show_pairs_scatter(diag="wrong value", upper="contour")

    def test_inspect_tradeoff(self):
        pytest.importorskip("altair")
        experiments, outcomes = utilities.load_flu_data()
        y = flu_classify(outcomes)

        alg = prim.Prim(experiments, y)
        box = alg.find_box()
        box.inspect_tradeoff()


class TestPrim:
    def test_log_progress(self):
        # the progress message reports the outcome of the remaining points,
        # not their indices
        from unittest import mock

        rng = np.random.default_rng(0)
        x = pd.DataFrame({"a": rng.random(200), "b": rng.random(200)})
        y = (x.a > 0.7).astype(int).values

        prim_obj = prim.Prim(x, y)
        with mock.patch.object(prim._logger, "info") as info:
            prim_obj._log_progress()
        message = info.call_args[0][0]
        assert (
            message == f"200 points remaining, containing {y.sum()} cases of interest"
        )

        y_continuous = x.a.values * 10
        regression_obj = prim.RegressionPrim(x, y_continuous)
        with mock.patch.object(prim._logger, "info") as info:
            regression_obj._log_progress()
        message = info.call_args[0][0]
        assert message == f"200 points remaining, with mean of {np.mean(y_continuous)}"

    def test_uninformative_columns_dropped(self):
        rng = np.random.default_rng(0)
        x = pd.DataFrame(
            {
                "scenario": np.arange(100),
                "a": rng.random(100),
                "constant": 2.0,
                "model": pd.Categorical(["m"] * 100),
                "lever": pd.Categorical(rng.choice(["p", "q"], 100)),
            }
        )
        prim_obj = prim.Prim(x, (x.a > 0.5).astype(int).values)
        assert prim_obj.x.columns.tolist() == ["a", "lever"]
        assert prim_obj.box_init.columns.tolist() == ["a", "lever"]

    """Test for prim algorithm."""

    def test_boxes(self):
        x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 1)], columns=["a", "b", "c"])
        y = np.array([0, 1, 1])

        prim_obj = prim.Prim(x, y)
        boxes = prim_obj.boxes

        assert len(boxes) == 1, "box length not correct"

        # real data test case
        x, outcomes = utilities.load_flu_data()
        y = flu_classify(outcomes)

        prim_obj = prim.Prim(x, y)
        prim_obj.find_box()
        boxes = prim_obj.boxes
        assert len(boxes) == 1, "box length not correct"

    def test_quantile(self):
        data = pd.Series(np.arange(10))
        assert prim.get_quantile(data, 0.9) == 8.5
        assert prim.get_quantile(data, 0.95) == 8.5
        assert prim.get_quantile(data, 0.1) == 0.5
        assert prim.get_quantile(data, 0.05) == 0.5

        data = pd.Series(1)
        assert prim.get_quantile(data, 0.9) == 1
        assert prim.get_quantile(data, 0.95) == 1
        assert prim.get_quantile(data, 0.1) == 1
        assert prim.get_quantile(data, 0.05) == 1

        data = pd.Series([1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9])
        assert prim.get_quantile(data, 0.9) == 8.5
        assert prim.get_quantile(data, 0.95) == 8.5
        assert prim.get_quantile(data, 0.1) == 1.5
        assert prim.get_quantile(data, 0.05) == 1.5

    # def test_box_init(self):
    #     fixme this is all regression style tests
    #     # test init box without NANS
    #     x = pd.DataFrame([(0, 1, 2), (2, 5, 6), (3, 2, 7)], columns=["a", "b", "c"])
    #     y = np.array([0, 1, 2])
    #
    #     prim_obj = prim.Prim(x, y, threshold=0.5, mode=RuleInductionType.REGRESSION)
    #     box_init = prim_obj.box_init
    #
    #     # some test on the box
    #     assert box_init.loc[0, "a"] == 0
    #     assert box_init.loc[1, "a"] == 3
    #     assert box_init.loc[0, "b"] == 1
    #     assert box_init.loc[1, "b"] == 5
    #     assert box_init.loc[0, "c"] == 2
    #     assert box_init.loc[1, "c"] == 7
    #
    #     # heterogeneous without NAN
    #     x = pd.DataFrame(
    #         [
    #             [0.1, 0, "a"],
    #             [0.2, 1, "b"],
    #             [0.3, 2, "a"],
    #             [0.4, 3, "b"],
    #             [0.5, 4, "a"],
    #             [0.6, 5, "a"],
    #             [0.7, 6, "b"],
    #             [0.8, 7, "a"],
    #             [0.9, 8, "b"],
    #             [1.0, 9, "a"],
    #         ],
    #         columns=["a", "b", "c"],
    #     )
    #     y = np.arange(0, x.shape[0])
    #
    #     prim_obj = prim.Prim(x, y, threshold=0.5, mode=RuleInductionType.REGRESSION)
    #     box_init = prim_obj.box_init
    #
    #     # some test on the box
    #     assert box_init["a"][0] == 0.1
    #     assert box_init["a"][1] == 1.0
    #     assert box_init["b"][0] == 0
    #     assert box_init["b"][1] == 9
    #     assert box_init["c"][0] == {"a", "b"}
    #     assert box_init["c"][1] == {"a", "b"}

    def test_find_box(self):
        x, outcomes = utilities.load_flu_data()
        y = flu_classify(outcomes)

        prim_obj = prim.Prim(x, y)
        box_1 = prim_obj.find_box()
        prim_obj._update_yi_remaining(prim_obj)

        after_find = box_1.yi.shape[0] + prim_obj.yi_remaining.shape[0]
        assert after_find, prim_obj.y.shape[0]

        box_2 = prim_obj.find_box()
        prim_obj._update_yi_remaining(prim_obj)

        after_find = (
            box_1.yi.shape[0] + box_2.yi.shape[0] + prim_obj.yi_remaining.shape[0]
        )
        assert after_find, prim_obj.y.shape[0]

    def test_guivarch_does_not_change_y(self):
        """Regression test: the guivarch update function should not change y.

        Previously, the cases of interest in the boxes that were found were
        set to zero in the y array of the user.
        """
        rng = np.random.default_rng(42)
        n = 1000
        x = pd.DataFrame({"a": rng.random(n), "b": rng.random(n), "c": rng.random(n)})
        y = ((x.a > 0.6) & (x.b < 0.4)).values
        y_original = y.copy()

        prim_obj = prim.Prim(x, y, update_function="guivarch")
        box_1 = prim_obj.find_box()
        prim_obj.find_box()

        np.testing.assert_array_equal(y, y_original)
        # cases of interest in the first box are no longer of interest
        assert box_1.yi.shape[0] > 0
        assert not prim_obj.y[box_1.yi].any()

    def test_discrete_peel(self):
        x = pd.DataFrame(
            np.random.randint(0, 10, size=(100,), dtype=int), columns=["a"]
        )
        y = np.zeros(100)
        y[x.a > 5] = 1

        primalg = prim.Prim(x, y)
        boxlims = primalg.box_init
        box = prim.PrimBox(primalg, boxlims, primalg.yi)

        peels = primalg._discrete_peel(box, "a", 0, primalg.x_int)

        assert len(peels) == 2
        for peel in peels:
            assert len(peel) == 2

            indices, tempbox = peel

            assert isinstance(indices, np.ndarray)
            assert isinstance(tempbox, pd.DataFrame)

        # have modified boxlims as starting point
        primalg = prim.Prim(x, y)
        boxlims = primalg.box_init
        boxlims.a = [1, 8]
        box = prim.PrimBox(primalg, boxlims, primalg.yi)

        peels = primalg._discrete_peel(box, "a", 0, primalg.x_int)

        assert len(peels) == 2
        for peel in peels:
            assert len(peel) == 2

            indices, tempbox = peel

            assert isinstance(indices, np.ndarray)
            assert isinstance(tempbox, pd.DataFrame)

        # have modified boxlims as starting point
        x.loc[x.a > 5, "a"] = 5
        primalg = prim.Prim(x, y)
        boxlims = primalg.box_init
        boxlims.a = [5, 8]
        box = prim.PrimBox(primalg, boxlims, primalg.yi)

        peels = primalg._discrete_peel(box, "a", 0, primalg.x_int)
        assert len(peels) == 2

        # a constant column is dropped before peeling, so it never reaches
        # _discrete_peel; with no informative column left, Prim refuses
        x.loc[x.a < 5, "a"] = 5
        with pytest.raises(EMAError):
            prim.Prim(x, y)

    def test_categorical_peel(self):
        x = pd.DataFrame(
            list(
                zip(
                    np.random.rand(10),
                    ["a", "b", "a", "b", "a", "a", "b", "a", "b", "a"],
                )
            ),
            columns=["a", "b"],
        )

        y = np.random.randint(0, 1, (10,))
        y = y.astype(int)

        prim_obj = prim.Prim(x, y)
        box_lims = pd.DataFrame([(0, {"a", "b"}), (1, {"a", "b"})], columns=["a", "b"])
        box = prim.PrimBox(prim_obj, box_lims, prim_obj.yi)

        u = "b"
        x = x.select_dtypes(exclude=np.number).values
        j = 0
        peels = prim_obj._categorical_peel(box, u, j, x)

        assert len(peels) == 2

        for peel in peels:
            pl = peel[1][u]
            assert len(pl[0]) == 1
            assert len(pl[1]) == 1

        a = ("a",)
        b = ("b",)
        x = pd.DataFrame(
            list(zip(np.random.rand(10), [a, b, a, b, a, a, b, a, b, a])),
            columns=["a", "b"],
        )

        y = np.random.randint(0, 2, (10,))
        y = y.astype(int)

        prim_obj = prim.Prim(x, y)
        box_lims = prim_obj.box_init
        box = prim.PrimBox(prim_obj, box_lims, prim_obj.yi)

        u = "b"
        x = x.select_dtypes(exclude=np.number).values
        j = 0
        peels = prim_obj._categorical_peel(box, u, j, x)

        assert len(peels) == 2

        for peel in peels:
            pl = peel[1][u]
            assert len(pl[0]) == 1
            assert len(pl[1]) == 1

    def test_categorical_paste(self):
        a = np.random.rand(10)
        b = ["a", "b", "a", "b", "a", "a", "b", "a", "b", "a"]
        x = pd.DataFrame(list(zip(a, b)), columns=["a", "b"])
        x["b"] = x["b"].astype("category")

        y = np.random.randint(0, 2, (10,))
        y = y.astype(int)

        prim_obj = prim.Prim(x, y)
        box_lims = pd.DataFrame([(0, {"a"}), (1, {"a"})], columns=x.columns)

        yi = np.where(x.loc[:, "b"] == "a")

        box = prim.PrimBox(prim_obj, box_lims, yi)

        u = "b"
        pastes = prim_obj._categorical_paste(box, u, x, ["b"])

        assert len(pastes) == 1

        for paste in pastes:
            indices, box_lims = paste

            assert indices.shape[0] == 10
            assert box_lims[u][0] == {"a", "b"}

    def test_constrained_prim(self):
        experiments, outcomes = utilities.load_flu_data()
        y = flu_classify(outcomes)

        prim.run_constrained_prim(experiments, y, issignificant=True)


def test_inspect_categorical_restriction():
    """Regression test: inspect a box with a restricted categorical dimension.

    Previously, this raised a TypeError with pandas 3 because the sets of
    categories were assigned into a DataFrame of floats.
    """
    rng = np.random.default_rng(42)
    n = 1000
    x = pd.DataFrame(
        {
            "a": rng.random(n),
            "b": rng.random(n),
            "c": pd.Categorical(rng.choice(["p", "q", "r"], n)),
        }
    )
    y = ((x.a > 0.6) & (x.c != "r")).values

    box = prim.Prim(x, y).find_box()
    assert box.box_lim["c"][0] == {"p", "q"}

    _stats, box_lim = box.inspect(style="data")[0]
    assert box_lim.loc["c"].iloc[0] == {"p", "q"}
    assert box_lim.loc["c"].iloc[1] == {"p", "q"}
    assert box_lim.loc["a"].iloc[0] > 0.5
    # qp values, -1 is replaced by nan
    assert box_lim.loc["a"].iloc[2] < 0.05
    assert np.isnan(box_lim.loc["a"].iloc[3])
    assert box_lim.loc["c"].iloc[2] < 0.05

    # table and graph style
    box.inspect(style="table")
    box.inspect(style="graph")
    plt.close("all")

    # numeric only still gives floats
    box = prim.Prim(x[["a", "b"]], y).find_box()
    _stats, box_lim = box.inspect(style="data")[0]
    assert all(dtype == np.dtype(float) for dtype in box_lim.dtypes)


def test_pca():
    experiments, outcomes = utilities.load_flu_data()
    y = outcomes["deceased_population_region_1"][:, -1]

    # fail on non numeric columns
    with pytest.raises(ValueError):
        prim.pca_preprocess(experiments, y)
    experiments = experiments.drop(["scenario", "policy", "model"], axis=1)

    # fail on y not being binary
    with pytest.raises(ValueError):
        prim.pca_preprocess(experiments, y)

    # behave correctly
    y = y > 1e6
    rotated_experiments, _rotation = prim.pca_preprocess(experiments, y)

    assert rotated_experiments.shape == experiments.shape

    subsets = {
        "region 1": [
            "additional_seasonal_immune_population_fraction_R1",
            "fatality_ratio_region_1",
            "infection_ratio_region_1",
            "initial_immune_fraction_of_the_population_of_region_1",
            "normal_contact_rate_region_1",
            "permanent_immune_population_fraction_R1",
            "recovery_time_region_1",
            "root_contact_rate_region_1",
            "susceptible_to_immune_population_delay_time_region_1",
        ],
        "region 2": [
            "additional_seasonal_immune_population_fraction_R2",
            "fatality_rate_region_2",
            "infection_rate_region_2",
            "initial_immune_fraction_of_the_population_of_region_2",
            "normal_contact_rate_region_2",
            "permanent_immune_population_fraction_R2",
            "recovery_time_region_2",
            "root_contact_ratio_region_2",
            "susceptible_to_immune_population_delay_time_region_2",
        ],
    }
    experiments = experiments.drop("normal_interregional_contact_rate", axis=1)
    rotated_experiments, _rotation = prim.pca_preprocess(experiments, y, subsets)
    assert rotated_experiments.shape == experiments.shape


def test_pca_rotation_is_real():
    """Regression test: the rotated experiments are real numbers.

    Previously, the rotation was determined with np.linalg.eig, which can
    return complex numbers. PRIM cannot peel on complex columns, so PCA-PRIM
    returned a single box covering all experiments.
    """
    experiments, outcomes = utilities.load_flu_data()
    experiments = experiments.drop(["scenario", "policy", "model"], axis=1)
    y = outcomes["deceased_population_region_1"][:, -1] > 1e6

    rotated_experiments, rotation = prim.pca_preprocess(experiments, y)

    assert all(dtype == np.dtype(float) for dtype in rotated_experiments.dtypes)
    assert all(dtype == np.dtype(float) for dtype in rotation.dtypes)
    # the rotation is orthonormal
    np.testing.assert_allclose(
        rotation.values.T @ rotation.values, np.eye(rotation.shape[0]), atol=1e-10
    )

    box = prim.Prim(rotated_experiments, y).find_box()
    assert len(box.peeling_trajectory) > 1
    assert box.density > 0.9


class TestRegressionPrim:
    """Tests for prim in regression mode."""

    def test_all(self):
        experiments, outcomes = utilities.load_flu_data()
        y = outcomes["deceased_population_region_1"][:, -1]

        alg = prim.RegressionPrim(experiments, y)
        box = alg.find_box()

        box.inspect(10)
        box.inspect(10, style="graph")
        plt.draw()
        ret = box.inspect(10, style="data")[0]
        assert len(ret) == 2

        box.show_pairs_scatter()
        plt.draw()

        alg = prim.RegressionPrim(experiments, y, maximization=False)
        assert alg._maximization is False
        box = alg.find_box()

        column = box.peeling_trajectory["mean"]
        assert column.iloc[0] > column.iloc[-1]

    def _load(self):
        x, outcomes = utilities.load_flu_data()
        y = outcomes["deceased_population_region_1"][:, -1]
        return x, y / y.max()

    def test_minimization(self):
        # minimizing y must give exactly the boxes of maximizing -y, pastes
        # included (pastes used to require the mean to get worse)
        x, y = self._load()
        box_min = prim.RegressionPrim(
            x, y, maximization=False, peel_alpha=0.1
        ).find_box()
        box_max = prim.RegressionPrim(x, -y, peel_alpha=0.1).find_box()

        assert len(box_min.box_lims) == len(box_max.box_lims)
        for lims_min, lims_max in zip(box_min.box_lims, box_max.box_lims):
            pd.testing.assert_frame_equal(lims_min, lims_max)
        assert box_min.mean < np.mean(y)
        assert np.any(np.diff(box_min.peeling_trajectory["mass"].values) > 0)  # pasted

    def test_rank_candidate(self):
        x, y = self._load()
        # equal objective: the box with more unrestricted dimensions ranks first
        for maximization in (True, False):
            alg = prim.RegressionPrim(x, y, maximization=maximization)
            scores = [(0.5, 3, "fewer unrestricted"), (0.5, 7, "more unrestricted")]
            scores.sort(key=alg._rank_candidate, reverse=True)
            assert scores[0][2] == "more unrestricted"
        # different objective: best objective first, in either direction
        scores = [(0.2, 9, "low"), (0.8, 1, "high")]
        alg = prim.RegressionPrim(x, y)
        assert sorted(scores, key=alg._rank_candidate, reverse=True)[0][2] == "high"
        alg = prim.RegressionPrim(x, y, maximization=False)
        assert sorted(scores, key=alg._rank_candidate, reverse=True)[0][2] == "low"

    def test_show_ppt(self):
        x, y = self._load()
        box = prim.RegressionPrim(x, y).find_box()
        fig = box.show_ppt()
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["mean", "rmse", "mass", "restricted_dim"]
        plt.close("all")

    def test_binary_only_methods(self):
        x, y = self._load()
        box = prim.RegressionPrim(x, y).find_box()
        for method in ("resample", "evaluate", "show_tradeoff", "inspect_tradeoff"):
            with pytest.raises(NotImplementedError, match="binary PRIM"):
                getattr(box, method)()
        with pytest.raises(AttributeError, match=r"RegressionPrimBox.*no_such_thing"):
            _ = box.no_such_thing

    def test_update_function(self):
        x, y = self._load()
        with pytest.raises(ValueError, match="guivarch"):
            prim.RegressionPrim(x, y, update_function="guivarch")


def test_numeric_dtypes():
    """Regression test: numeric columns that are not float64 or int64.

    Previously, a float32 column raised a TypeError with pandas 3, and
    integer columns other than int32 and int64 were silently ignored.
    """
    rng = np.random.default_rng(42)
    n = 1000
    x = pd.DataFrame(
        {
            "a": rng.random(n).astype(np.float32),
            "b": rng.random(n),
            "i": rng.integers(0, 10, n).astype(np.int16),
            "j": rng.integers(0, 10, n).astype(np.uint8),
        }
    )
    x_original = x.copy()

    # depends only on the float32 column
    box = prim.Prim(x, (x.a > 0.6).values).find_box()
    assert box.density > 0.95
    assert box.box_lim["a"][0] > 0.5

    # depends only on the int16 column
    box = prim.Prim(x, (x.i > 6).values).find_box()
    assert box.density > 0.95
    assert box.box_lim["i"][0] > 6

    # depends only on the uint8 column
    box = prim.Prim(x, (x.j < 3).values).find_box()
    assert box.density > 0.95
    assert box.box_lim["j"][1] < 3

    # the data of the user is not changed
    pd.testing.assert_frame_equal(x, x_original)


def test_inspect_tradeoff_without_altair(monkeypatch):
    experiments, outcomes = utilities.load_flu_data()
    box = prim.Prim(experiments, flu_classify(outcomes)).find_box()
    monkeypatch.setattr(prim, "alt", None)
    with pytest.raises(ImportError, match="ema_workbench\\[graph\\]"):
        box.inspect_tradeoff()


@pytest.fixture
def filtered_experiments():
    """Experiments with an index that does not start at 0, and a binary y."""
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.random((1000, 3)), columns=["a", "b", "c"])
    x = x[x["c"] > 0.2]
    y = (x["a"] < 0.3) & (x["b"] < 0.6)
    return x, y


def test_series_as_y(filtered_experiments):
    """Regression test: a Series with the same index as x can be used as y.

    Previously, the index was used as if it is a position, so y was combined with
    the wrong experiments, or a KeyError was raised.
    """
    x, y = filtered_experiments
    expected = prim.Prim(x, y.values).find_box()

    # a shuffled index silently gave wrong results, a filtered one an error
    index = np.random.default_rng(1).permutation(len(x))
    for x_i, y_i in ((x, y), (x.set_index(index), y.set_axis(index))):
        box = prim.Prim(x_i, y_i).find_box()
        assert box.coverage == expected.coverage
        assert box.density == expected.density
        pd.testing.assert_frame_equal(box.box_lim, expected.box_lim)


@pytest.mark.parametrize("dtype", [int, float])
def test_pca_preprocess_with_zeros_and_ones(filtered_experiments, dtype):
    """Regression test: 0 and 1 give the same rotation as False and True.

    Previously, 0 and 1 were used as labels of experiments.
    """
    x, y = filtered_experiments
    expected_x, expected_rotation = prim.pca_preprocess(x, y.values)

    rotated_x, rotation = prim.pca_preprocess(x, y.values.astype(dtype))
    pd.testing.assert_frame_equal(rotation, expected_rotation)
    pd.testing.assert_frame_equal(rotated_x, expected_x)


def test_resample_second_box(filtered_experiments):
    """Regression test: resample is available for all boxes, not only the first."""
    x, y = filtered_experiments
    y = y.values | (x["a"] > 0.8).values
    prim_obj = prim.Prim(x, y)
    prim_obj.find_box()
    box = prim_obj.find_box()

    scores = box.resample(iterations=2, rng=42)
    assert set(scores.index) == {"a", "b", "c"}


def _sample_mixed(n, seed):
    """Experiments with all types of columns, and a y with two separate regions."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "a": rng.random(n),
            "b": rng.random(n),
            "i": rng.integers(0, 10, n),
            "c": rng.choice(["x", "y", "z"], n),
            "flag": rng.choice([True, False], n),
        }
    )
    y = ((x.a > 0.6) & (x.c != "x")) | ((x.a < 0.3) & (x.i > 5) & x.flag)
    return x, y.values ^ (rng.random(n) < 0.05)


@pytest.mark.parametrize("failed_runs", [False, True])
@pytest.mark.parametrize("update_function", ["default", "guivarch"])
def test_evaluate_on_original_data(update_function, failed_runs):
    """Evaluating the original data gives the peeling trajectory, for every box."""
    x, y = _sample_mixed(500, 42)
    if failed_runs:
        # the values behind the mask should not matter
        failed = np.random.default_rng(1).random(500) < 0.1
        y = np.ma.masked_array(np.where(failed, np.nan, y), mask=failed)
    alg = prim.Prim(x, y, update_function=update_function)
    boxes = [alg.find_box()]
    boxes[0].select(10)  # not the last box, which later boxes should respect
    boxes += [alg.find_box(), alg.find_box()]

    for box in boxes:
        assert box.peeling_trajectory.res_dim.max() > 0
        pd.testing.assert_frame_equal(
            box.evaluate(x, y), box.peeling_trajectory, check_dtype=False
        )


def test_evaluate_known_answer():
    """Only real restrictions count, and columns are matched by name."""
    x = pd.DataFrame({"a": [0.1, 0.4, 0.6, 0.9], "c": ["x", "y", "x", "y"]})
    alg = prim.Prim(x, np.array([0, 0, 1, 1]))
    box = PrimBox(alg, alg.box_init, alg.yi)
    box_lim = alg.box_init.copy()
    box_lim.loc[0, "a"] = 0.5
    box.update(box_lim, np.array([2, 3]))

    # 1.5 and "z" are outside the original data, but not outside the box
    x_new = pd.DataFrame(
        {"other": 0, "c": ["z", "x", "y", "x"], "a": [1.5, 0.7, 0.2, -1.0]},
        index=[7, 3, 5, 1],
    )
    results = box.evaluate(x_new, pd.Series([1, 0, 1, 0]))
    assert results.n.tolist() == [4, 2]
    assert results.k.tolist() == [2, 1]
    assert results.coverage.tolist() == [1, 0.5]
    assert results.density.tolist() == [0.5, 0.5]
    assert results.mass.tolist() == [1, 0.5]
    assert results.res_dim.tolist() == [0, 1]

    # unrestricted columns are not needed
    pd.testing.assert_frame_equal(box.evaluate(x_new[["a"]], [1, 0, 1, 0]), results)

    # no new experiments in the box, and no cases of interest
    results = box.evaluate(pd.DataFrame({"a": [0.1, 0.2]}), np.array([0, 0]))
    assert results.n.tolist() == [2, 0]
    assert np.isnan(results.density[1])
    assert results.coverage.isna().all()


def test_evaluate_constrained_prim():
    x, y = _sample_mixed(300, 3)
    box = prim.run_constrained_prim(x, y)
    pd.testing.assert_frame_equal(
        box.evaluate(x, y)[["coverage", "density", "mass"]],
        box.peeling_trajectory[["coverage", "density", "mass"]],
        check_dtype=False,
    )


def test_evaluate_invalid_input():
    x, y = _sample_mixed(300, 4)
    box = prim.Prim(x, y).find_box()
    with pytest.raises(ValueError, match="one-dimensional"):
        box.evaluate(x, np.column_stack([y, y]))
    with pytest.raises(ValueError, match="len"):
        box.evaluate(x, y[:-1])
    with pytest.raises(ValueError, match="0s and 1s"):
        box.evaluate(x, np.where(y, 2.5, 0))
    with pytest.raises(ValueError, match="0s and 1s"):
        box.evaluate(x, np.where(y, np.nan, 0))
    with pytest.raises(ValueError, match=r"missing columns.*'a'"):
        box.evaluate(x.drop(columns="a"), y)
