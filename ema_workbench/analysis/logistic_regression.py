"""Logistic regression for scenario discovery.

The module draws its inspiration from Quinn et al (2018) 10.1029/2018WR022743
and Lamontagne et al (2019). The implementation here generalizes their work
and embeds it in a more typical scenario discovery workflow with a posteriori
selection of the appropriate number of dimensions to include. It is modeled
as much as possible on the api used for PRIM and CART.

"""

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from ..util import get_module_logger
from . import scenario_discovery_util as sdutil
from .prim_util import CurEntry

__all__ = ["Logit"]

_logger = get_module_logger(__name__)


# Created on 14 Mar 2019
#
# .. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>


def calculate_covden(fitted_model, x, y, step=0.1):
    """Helper function for calculating coverage and density across a number of levels.

    Parameters
    ----------
    fitted_model
    x : DataFrame
    y : numpy Array
    step : float, optional

    """
    predicted = fitted_model.predict(x.loc[:, fitted_model.params.index])
    coverage = []
    density = []
    thresholds = np.arange(0, 1 + step, step)
    for threshold in thresholds:
        precision, recall = calculate_covden_for_treshold(predicted, y, threshold)

        density.append(precision)
        coverage.append(recall)
    return coverage, density, thresholds


def calculate_covden_for_treshold(predicted, y, threshold):
    """Helper function for calculating coverage and density."""
    tp = np.sum((predicted > threshold) & y)
    fp = np.sum((predicted > threshold) & (np.logical_not(y)))
    fn = np.sum((np.logical_not(predicted > threshold)) & y)

    precision = tp / max((tp + fp), 1)
    recall = tp / (tp + fn)

    return precision, recall


def contours(ax, model, xlabel, ylabel, levels):
    """Helper function for plotting contours.

    Parameters
    ----------
    ax : axes instance
    xlabel : str
    ylabel : str
    levels : list of floats in interval [0, 1]

    """
    x_grid, y_grid = np.meshgrid(np.arange(-0.1, 1.1, 0.01), np.arange(-0.1, 1.1, 0.01))

    x_flatten = x_grid.flatten()
    y_flatten = y_grid.flatten()

    shape = x_flatten.shape[0], len(model.params.index)
    data = pd.DataFrame(np.ones(shape), columns=model.params.index)
    cols = model.params.index.values.tolist()
    cols.remove("Intercept")

    base_data = data.copy()
    base_data.loc[:, cols] = data.loc[:, cols].multiply(0.5)

    x = base_data.copy()
    x[xlabel] = x_flatten
    x[ylabel] = y_flatten

    z = model.predict(x)
    z_grid = np.reshape(z.values, x_grid.shape)

    # rgb = [255*entry for entry in sns.color_palette()[0]]
    # hsl = 244, 80.9, 39
    # rgb = [255*entry for entry in sns.color_palette()[1]]
    # hsl = 28, 100, 52.7

    cmap = sns.diverging_palette(
        244, 28, s=99.9, l=52.7, n=len(levels) - 1, as_cmap=True
    )
    ax.contourf(x_grid, y_grid, z_grid, levels, cmap=cmap, zorder=0)


class Logit:
    """Interactive logistic regression using BIC based forward selection.

    Parameters
    ----------
    x : DataFrame
    y : numpy Array
    threshold : float


    Attributes
    ----------
    coverage : float
               coverage of currently selected model
    density : float
               density of currently selected model
    res_dim : int
              number of restricted dimensions of currently selected model
    peeling_trajectory : DataFrame
                         stats for each model in peeling trajectory
    models : list
               list of models associated with each model on the peeling
               trajectory

    """

    # TODO:: peeling trajectory is a misnomer, requires fix to CurEntry

    coverage = CurEntry(float)
    density = CurEntry(float)
    res_dim = CurEntry(int)

    sep = "!?!"

    @property
    def threshold(self):
        """Return threshold."""
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        self._threshold = value

        for i, model in enumerate(self.models):
            predicted = model.predict(self._normalized.loc[:, model.params.index])

            den, cov = calculate_covden_for_treshold(predicted, self.y, value)
            self.peeling_trajectory.loc[i, "coverage"] = cov
            self.peeling_trajectory.loc[i, "density"] = den

    def __init__(self, x, y, threshold=0.95):
        """Init."""
        # drop the id of the scenario, and any column with fewer than two distinct
        # values, such as model or policy if there is only one of each, as in
        # the other scenario discovery techniques. A column with a single value
        # cannot be normalized.
        x = sdutil._drop_uninformative_columns(x)

        # y can be a DataArray or Series, e.g., derived from a time series outcome.
        # asanyarray keeps the mask of failed experiments
        y = np.asanyarray(y)

        self.x = x
        self.y = y
        self.models = []
        self._cur_box = -1
        self.threshold = threshold

        # prepare data
        # ensure everything is a float. By default, the dummies are boolean,
        # as are any boolean columns in x, which cannot be normalized.
        dummies = pd.get_dummies(x, prefix_sep=self.sep, dtype=float).astype(float)

        self.dummiesmap = {}
        for column, values in self.x.select_dtypes(exclude=np.number).items():
            mapping = {str(entry): entry for entry in values.unique()}
            self.dummiesmap[column] = mapping

        self.feature_names = dummies.columns.values.tolist()

        normalized = (dummies - dummies.min()) / (dummies.max() - dummies.min())
        normalized["Intercept"] = np.ones(np.shape(x)[0])
        self._normalized = normalized

        columns = ["coverage", "density", "res_dim", "id"]
        self.peeling_trajectory = pd.DataFrame(columns=columns)

    def run(self, **kwargs):
        """Run logistic regression using forward selection.

        The code uses the Bayesian Information Criterion for selecting
        whether and if so which dimension to add.

        Parameters
        ----------
        kwargs are passed on to model.fit. For details, see https://www.statsmodels.org/dev/generated/statsmodels.discrete.discrete_model.Logit.fit.html#statsmodels.discrete.discrete_model.Logit.fit

        """
        remaining = set(self._normalized.columns)

        selected = []
        current_score, best_new_score = sys.float_info.max, sys.float_info.max
        while remaining and current_score == best_new_score:
            scores_with_candidates = []
            for candidate in remaining:
                data = self._normalized.loc[:, [*selected, candidate, "Intercept"]]
                model = sm.Logit(self.y, data.astype(float))

                try:
                    model = model.fit(**kwargs)
                except np.linalg.LinAlgError:
                    continue

                score = model._results.bic

                scores_with_candidates.append((score, candidate, model))

            scores_with_candidates.sort(reverse=True)
            best_new_score, best_candidate, model = scores_with_candidates.pop()

            if current_score > best_new_score:
                remaining.remove(best_candidate)
                selected.append(best_candidate)

                self.update(model, selected)
                current_score = best_new_score

    def update(self, model, selected):
        """Helper function.

        It adds a model to the collection of models and
        update the associated attributes.

        Parameters
        ----------
        model : statsmodel fitted logit model
        selected : list of str

        """
        predicted = model.predict(self._normalized.loc[:, [*selected, "Intercept"]])
        den, cov = calculate_covden_for_treshold(predicted, self.y, self.threshold)

        self.models.append(model)
        i = self.peeling_trajectory.shape[0]

        data = {"coverage": cov, "density": den, "res_dim": len(selected), "id": i}
        new_row = pd.DataFrame([data])

        self.peeling_trajectory = pd.concat(
            [self.peeling_trajectory, new_row], ignore_index=True, sort=True
        )
        # coverage, density, and res_dim are those of the latest model
        self._cur_box = i

    def show_tradeoff(self, cmap=mpl.cm.viridis, annotated=False):  # @UndefinedVariable
        """Visualize the trade-off between coverage and density.

        Color is used to denote the number of restricted dimensions.

        Parameters
        ----------
        cmap : valid matplotlib colormap
        annotated : bool, optional. Shows point labels if True.

        Returns
        -------
        a Figure instance

        """
        return sdutil.plot_tradeoff(
            self.peeling_trajectory, cmap=cmap, annotated=annotated
        )

    # @UndefinedVariable
    def show_threshold_tradeoff(self, i, cmap=mpl.cm.viridis_r, step=0.1):
        """Visualize the trade-off between coverage and density for  model i.

        Parameters
        ----------
        i : int
        cmap : valid matplotlib colormap
        step : float, optional

        Returns
        -------
        a Figure instance

        """
        # TODO:: might it be possible to flip the colorbar?

        fitted_model = self.models[i]
        x = self._normalized.loc[:, fitted_model.params.index.values]
        coverage, density, thresholds = calculate_covden(
            fitted_model, x, self.y, step=step
        )

        fig = plt.figure()
        ax = fig.add_subplot(111, aspect="equal")

        ncolors = cmap.N
        norm = mpl.colors.BoundaryNorm(thresholds, ncolors)

        p = ax.scatter(coverage, density, c=thresholds, norm=norm, cmap=cmap)
        ax.set_ylabel("density")
        ax.set_xlabel("coverage")
        ax.set_ylim(bottom=0, top=1.2)
        ax.set_xlim(left=0, right=1.2)

        ticklocs = thresholds
        cb = fig.colorbar(p, spacing="uniform", ticks=ticklocs, drawedges=True)
        cb.set_label("thresholds")

        return fig

    def inspect(self, i, step=0.1):
        """Inspect model i by showing the threshold tradeoff and summary.

        Parameters
        ----------
        i : int
        step : float between [0, 1]

        """
        model = self.models[i]
        x = self._normalized.loc[:, model.params.index.values]
        coverage, density, thresholds = calculate_covden(model, x, self.y, step=step)
        data = pd.DataFrame(
            {"coverage": coverage, "density": density, "thresholds": thresholds}
        )
        print(data)
        print()

        print(model.summary2())

    def plot_pairwise_scatter(self, i, threshold=0.95):
        """Plot pairwise scatter plot of data points, with contours as background.

        Parameters
        ----------
        i : int
        threshold : float

        Returns
        -------
        Figure instance


        The lower triangle background is a binary contour based on the
        specified threshold. All axis not shown are set to a default value
        in the middle of their range

        The upper triangle shows a contour map with the conditional
        probability, again setting all non shown dimensions to a default value
        in the middle of their range.

        """
        model = self.models[i]

        columns = model.params.index.values.tolist()
        columns.remove("Intercept")
        x = self._normalized[columns]
        data = x.copy()

        # TODO:: have option to change
        # diag to CDF, gives you effectively the
        # regional sensitivity analysis results

        data["y"] = self.y  # for testing
        grid = sns.PairGrid(data=data, hue="y", vars=columns)
        grid.map_lower(plt.scatter, s=5)
        grid.map_diag(sns.kdeplot, fill=True)
        grid.add_legend()

        contour_levels = np.arange(0, 1.05, 0.05)
        for i, j in zip(*np.triu_indices_from(grid.axes, 1)):
            ax = grid.axes[i, j]
            ylabel = columns[i]
            xlabel = columns[j]
            contours(ax, model, xlabel, ylabel, contour_levels)

        levels = [0, threshold, 1]
        for i, j in zip(*np.tril_indices_from(grid.axes, -1)):
            ax = grid.axes[i, j]
            ylabel = columns[i]
            xlabel = columns[j]
            contours(ax, model, xlabel, ylabel, levels)

        fig = plt.gcf()
        return fig
