"""Plotting utility functions."""

from __future__ import annotations

import copy
import enum
from typing import Any

import matplotlib as mpl
import matplotlib.axes
import matplotlib.figure
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import xarray as xr

from ..util import EMAError, get_module_logger

# .. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>

__all__ = ["COLOR_LIST", "Density", "LegendEnum", "PlotType"]

_logger = get_module_logger(__name__)

COLOR_LIST = sns.color_palette()
"""Default color list"""
sns.set_palette(COLOR_LIST)

TIME = "TIME"
"""Default key for time"""


# ==============================================================================
# actual plotting functions
# ==============================================================================


class Density(enum.Enum):
    """Enum for different types of density plots."""

    KDE = "kde"
    """constant for plotting density as a kernel density estimate."""

    HIST = "hist"
    """constant for plotting density as a histogram."""

    BOXPLOT = "boxplot"
    """constant for plotting density as a boxplot."""

    VIOLIN = "violin"
    """constant for plotting density as a violin plot, which combines a
    Gaussian density estimate with a boxplot."""

    BOXENPLOT = "boxenplot"
    """constant for plotting density as a boxenplot."""


class LegendEnum(enum.Enum):
    """Enum for different styles of legends."""

    # used for legend
    LINE = "line"
    PATCH = "patch"
    SCATTER = "scatter"


class PlotType(enum.Enum):
    """Enum for different types of plots."""

    ENVELOPE = "envelope"
    """constant for plotting envelopes."""

    LINES = "lines"
    """constant for plotting lines."""

    ENV_LIN = "env_lin"
    """constant for plotting envelopes with lines."""


def plot_envelope(
    ax: matplotlib.axes.Axes,
    j: int,
    time: npt.NDArray,
    value: npt.NDArray,
    fill: bool = False,
) -> None:
    """Helper function, responsible for plotting an envelope.

    Parameters
    ----------
    ax : axes instance
    j : int
    time : ndarray
    value : ndarray
    fill : bool


    """
    n_missing = np.isnan(value).any(axis=1).sum()
    if n_missing:
        _logger.warning(
            f"{n_missing} of {value.shape[0]} experiments have missing values, "
            f"these values are ignored"
        )

    # plot minima and maxima
    minimum = np.nanmin(value, axis=0)
    maximum = np.nanmax(value, axis=0)

    color = get_color(j)

    if fill:
        #        ax.plot(time, minimum, color=color, alpha=0.3)
        #        ax.plot(time, maximum, color=color, alpha=0.3)
        ax.fill_between(time, minimum, maximum, facecolor=color, alpha=0.3)
    else:
        ax.plot(time, minimum, c=color)
        ax.plot(time, maximum, c=color)


def plot_histogram(
    ax: matplotlib.axes.Axes, values: npt.NDArray | list[npt.NDArray], log: bool
) -> Any:
    """Helper function, responsible for plotting a histogram.

    Parameters
    ----------
    ax : axes instance
    values : ndarray
    log : bool


    """
    if isinstance(values, list):
        color = [get_color(i) for i in range(len(values))]
    else:
        color = get_color(0)
    a = ax.hist(
        values,
        bins=11,
        orientation="horizontal",
        histtype="bar",
        density=True,
        color=color,
        log=log,
    )
    if not log:
        ax.set_xticks([0, ax.get_xbound()[1]])
    return a


def plot_kde(ax: matplotlib.axes.Axes, values: list[npt.NDArray], log: bool) -> None:
    """Helper function, responsible for plotting a KDE.

    Parameters
    ----------
    ax : axes instance
    values : ndarray
    log : bool


    """
    for j, value in enumerate(values):
        color = get_color(j)
        kde_x, kde_y = determine_kde(value)
        ax.plot(kde_x, kde_y, c=color, ms=1, markevery=20)

        if log:
            ax.set_xscale("log")
        else:
            ax.set_xticks([0, ax.get_xaxis().get_view_interval()[1]])
            labels = [f"{0:.2g}", f"{ax.get_xlim()[1]:.2g}"]
            ax.set_xticklabels(labels)


def plot_boxplots(
    ax: matplotlib.axes.Axes,
    values: list[npt.NDArray],
    log: bool,
    group_labels: list[str] | None = None,
) -> None:
    """Helper function for plotting a boxplot.

    Parameters
    ----------
    ax : axes instance
    values : ndarray
    log : bool
    group_labels : list of str, optional


    """
    # if log:
    #     _logger.warning("log option ignored for boxplot")
    #
    # ax.boxplot(values)
    # if group_labels:
    #     ax.set_xticklabels(group_labels, rotation='vertical')

    if log:
        _logger.warning("log option ignored for boxplot")
    if not group_labels:
        group_labels = [""]

    dfs = []
    for k, v in zip(group_labels, values):
        v = pd.DataFrame(v)  # noqa:PLW2901
        v["id_var"] = k
        dfs.append(v)
    data = pd.concat(dfs)

    sns.boxplot(x="id_var", y=0, data=data, order=group_labels, ax=ax)


def plot_violinplot(
    ax: matplotlib.axes.Axes,
    values: list[npt.NDArray],
    log: bool,
    group_labels: list[str] | None = None,
) -> None:
    """Helper function for plotting violin plots on axes.

    Parameters
    ----------
    ax : axes instance
    values : ndarray
    log : bool
    group_labels : list of str, optional

    """
    if log:
        _logger.warning("log option ignored for violin plot")

    if not group_labels:
        group_labels = [""]

    a = dict(zip(group_labels, values))
    b = [pd.DataFrame({k: v}) for k, v in a.items()]
    c = [pd.melt(entry) for entry in b]
    data = pd.concat(c)

    sns.violinplot(x="variable", y="value", data=data, order=group_labels, ax=ax)


def plot_boxenplot(
    ax: matplotlib.axes.Axes,
    values: list[npt.NDArray],
    log: bool,
    group_labels: list[str] | None = None,
) -> None:
    """Helper function for plotting boxenplot plots on axes.

    Parameters
    ----------
    ax : axes instance
    values : ndarray
    log : bool
    group_labels : list of str, optional

    """
    if log:
        _logger.warning("log option ignored for boxenplot")
    if not group_labels:
        group_labels = [""]

    # the groups can differ in size, so build a long format dataframe per group
    data = pd.concat(
        [
            pd.DataFrame({"variable": label, "value": np.asarray(value)})
            for label, value in zip(group_labels, values)
        ]
    )

    sns.boxenplot(x="variable", y="value", data=data, order=group_labels, ax=ax)


def group_density(
    ax_d: matplotlib.axes.Axes,
    density: Density,
    outcomes: dict,
    outcome_to_plot: str,
    group_labels: list[str],
    log: bool = False,
    index: int = -1,
) -> None:
    """Helper function for plotting densities in case of grouped data.

    Parameters
    ----------
    ax_d : axes instance
    density : {HIST, BOXPLOT, VIOLIN, KDE}
    outcomes :  dict
    outcome_to_plot : str
    group_labels : list of str
    log : bool, optional
    index : int, optional

    Raises
    ------
    EMAError
        if density is unknown

    """
    values = [outcomes[key][outcome_to_plot][:, index] for key in group_labels]
    values = [value[~np.isnan(value)] for value in values]

    if density == Density.HIST:
        plot_histogram(ax_d, values, log)
    elif density == Density.BOXPLOT:
        plot_boxplots(ax_d, values, log, group_labels=group_labels)
    elif density == Density.VIOLIN:
        plot_violinplot(ax_d, values, log, group_labels=group_labels)
    elif density == Density.KDE:
        plot_kde(ax_d, values, log)
    elif density == Density.BOXENPLOT:
        plot_boxenplot(ax_d, values, log, group_labels=group_labels)
    else:
        raise EMAError(f"Unknown density plot type: {density}")

    ax_d.set_xlabel("")
    ax_d.set_ylabel("")


def simple_density(
    density: Density,
    value: npt.NDArray,
    ax_d: matplotlib.axes.Axes,
    ax: matplotlib.axes.Axes,
    log: bool,
) -> None:
    """Helper function, responsible for producing a density plot.

    Parameters
    ----------
    density : {HIST, BOXPLOT, VIOLIN, KDE}
    value : ndarray
    ax_d : axes instance
    ax : axes instance
    log : bool

    """
    value = value[~np.isnan(value[:, -1])]

    if density == Density.KDE:
        plot_kde(ax_d, [value[:, -1]], log)
    elif density == Density.HIST:
        plot_histogram(ax_d, value[:, -1], log)
    elif density == Density.BOXPLOT:
        plot_boxplots(ax_d, [value[:, -1]], log)
    elif density == Density.VIOLIN:
        plot_violinplot(ax_d, [value[:, -1]], log)
    elif density == Density.BOXENPLOT:
        plot_boxenplot(ax_d, [value[:, -1]], log)
    else:
        raise EMAError(f"Unknown density plot type: {density}")

    ax_d.get_yaxis().set_view_interval(
        ax.get_yaxis().get_view_interval()[0], ax.get_yaxis().get_view_interval()[1]
    )
    ax_d.set_ylim(
        bottom=ax.get_yaxis().get_view_interval()[0],
        top=ax.get_yaxis().get_view_interval()[1],
    )

    ax_d.set_xlabel("")
    ax_d.set_ylabel("")


def simple_kde(
    outcomes: dict[str, npt.NDArray],
    outcomes_to_show: list[str],
    colormap: str,
    log: bool,
    minima: dict[str, float],
    maxima: dict[str, float],
) -> tuple[matplotlib.figure.Figure, dict[str, matplotlib.axes.Axes]]:
    """Helper function for generating a density heatmap over time.

    Parameters
    ----------
    outcomes : dict
    outcomes_to_show : list of str
    colormap : str
    log : bool
    minima : dict
    maxima : dict

    """
    size_kde = 100
    fig, axes = plt.subplots(len(outcomes_to_show), squeeze=False)
    axes = axes[:, 0]

    axes_dict = {}

    # do the plotting
    for outcome_to_plot, ax in zip(outcomes_to_show, axes):
        axes_dict[outcome_to_plot] = ax

        outcome = outcomes[outcome_to_plot]

        kde_over_time = np.zeros(shape=(size_kde, outcome.shape[1]))
        ymin = minima[outcome_to_plot]
        ymax = maxima[outcome_to_plot]

        # make kde over time
        for j in range(outcome.shape[1]):
            # leave out failed experiments, which are masked or nan
            values = np.ma.masked_invalid(outcome[:, j]).compressed()
            kde_x = determine_kde(values, size_kde, ymin, ymax)[0]
            kde_x = kde_x / np.max(kde_x)

            if log:
                kde_x = np.log(kde_x + 1)
            kde_over_time[:, j] = kde_x

        sns.heatmap(kde_over_time[::-1, :], ax=ax, cmap=colormap, cbar=True)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_xlabel("time")
        ax.set_ylabel(outcome_to_plot)

    return fig, axes_dict


def make_legend(
    categories: list[str],
    ax: matplotlib.axes.Axes,
    ncol: int = 3,
    legend_type: LegendEnum = LegendEnum.LINE,
    alpha: float = 1,
) -> None:
    """Helper function responsible for making the legend.

    Parameters
    ----------
    categories : str or tuple
                 the categories in the legend
    ax : axes instance
         the axes with which the legend is associated
    ncol : int
           the number of columns to use
    legend_type : {LINES, SCATTER, PATCH}
                  whether the legend is linked to lines, patches, or scatter
                  plots
    alpha : float
            the alpha of the artists

    """
    some_identifiers = []
    labels = []
    for i, category in enumerate(categories):
        color = get_color(i)

        if legend_type == LegendEnum.LINE:
            artist = plt.Line2D([0, 1], [0, 1], color=color, alpha=alpha)  # TODO
        elif legend_type == LegendEnum.SCATTER:
            #             marker_obj = mpl.markers.MarkerStyle('o')
            #             path = marker_obj.get_path().transformed(
            #                              marker_obj.get_transform())
            #             artist  = mpl.collections.PathCollection((path,),
            #                                         sizes = [20],
            #                                         facecolors = COLOR_LIST[i],
            #                                         edgecolors = 'k',
            #                                         offsets = (0,0)
            #                                         )
            # TODO work around, should be a proper proxyartist for scatter
            # legends
            artist = mpl.lines.Line2D([0], [0], linestyle="none", c=color, marker="o")

        elif legend_type == LegendEnum.PATCH:
            artist = plt.Rectangle(
                (0, 0), 1, 1, edgecolor=color, facecolor=color, alpha=alpha
            )

        some_identifiers.append(artist)
        label = (
            "%.2f - %.2f" % category  # noqa: UP031
            if isinstance(category, tuple)
            else category
        )
        labels.append(str(label))

    ax.legend(
        some_identifiers,
        labels,
        ncol=ncol,
        loc=3,
        borderaxespad=0.1,
        mode="expand",
        bbox_to_anchor=(0.0, 1.1, 1.0, 0.102),
    )


def determine_kde(
    data: npt.NDArray,
    size_kde: int = 1000,
    ymin: float | None = None,
    ymax: float | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Helper function responsible for performing a KDE.

    Parameters
    ----------
    data : ndarray
    size_kde : int, optional
    ymin : float, optional
    ymax : float, optional

    Returns
    -------
    ndarray
        x values for kde
    ndarray
        y values for kde

    ..note:: x and y values are based on rotation as used in density
             plots for end states.


    """
    if not ymin:
        ymin = np.min(data)
    if not ymax:
        ymax = np.max(data)

    kde_y = np.linspace(ymin, ymax, size_kde)

    try:
        kde_x = stats.gaussian_kde(data)
        kde_x = kde_x.evaluate(kde_y)
    #         grid = GridSearchCV(KernelDensity(kernel='gaussian'),
    #                             {'bandwidth': np.linspace(ymin, ymax, 20)},
    #                             cv=20)
    #         grid.fit(data[:, np.newaxis])
    #         best_kde = grid.best_estimator_
    #         kde_x = np.exp(best_kde.score_samples(kde_y[:, np.newaxis]))
    except Exception as e:
        _logger.warning(f"error in determine_kde: {e}")
        kde_x = np.zeros(kde_y.shape)

    return kde_x, kde_y


def filter_scalar_outcomes(outcomes: dict[str, npt.NDArray]) -> dict[str, npt.NDArray]:
    """Helper function that removes non time series outcomes from all the utcomes.

    Parameters
    ----------
    outcomes : dict

    Returns
    -------
    dict
        the filtered outcomes


    """
    temp = {}
    for key, value in outcomes.items():
        if value.ndim < 2:
            _logger.info(f"outcome {key} not shown because it is not time series data")
        else:
            temp[key] = value
    return temp


def determine_time_dimension(
    outcomes: dict[str, npt.NDArray],
) -> tuple[npt.NDArray | None, dict[str, npt.NDArray]]:
    """Helper function for determining or creating time dimension.

    Parameters
    ----------
    outcomes : dict

    Returns
    -------
    ndarray


    """
    time = None
    try:
        time = outcomes["TIME"]
        time = time[0, :]
        outcomes.pop("TIME")
    except KeyError:
        values = iter(outcomes.values())
        for value in values:
            if value.ndim == 2:
                time = np.arange(0, value.shape[1])
                break

    if time is None:
        _logger.info("no time dimension found in results")
    return time, outcomes


def determine_time_indices(
    outcomes: dict[str, npt.NDArray | xr.DataArray],
) -> tuple[dict[str, npt.NDArray | None], dict[str, npt.NDArray]]:
    """Helper function for determining the time index of each outcome.

    The time index of an outcome is, in order of preference,

    1. the coordinates of the last dimension, if the outcome is a DataArray,
       e.g., the results of a TimeSeriesOutcome with a time index
    2. the outcome named "TIME", if there is one of the same length. This
       outcome is removed from the outcomes. For a DataArray, it is only used
       if the last dimension is "time".
    3. the position of the time steps: 0, 1, 2, ...

    Parameters
    ----------
    outcomes : dict

    Returns
    -------
    dict
        the time index for each outcome, or None for outcomes that are not
        time series
    dict
        the outcomes as numpy arrays, without "TIME"

    """
    outcomes = dict(outcomes)

    shared_time = None
    if TIME in outcomes:
        shared_time = np.asarray(outcomes.pop(TIME))[0, :]

    times = {}
    arrays = {}
    for key, value in outcomes.items():
        time = None
        if value.ndim == 2:
            if isinstance(value, xr.DataArray) and value.dims[-1] in value.coords:
                time = value.coords[value.dims[-1]].values
            elif (
                (not isinstance(value, xr.DataArray) or value.dims[-1] == "time")
                and shared_time is not None
                and shared_time.size == value.shape[1]
            ):
                time = shared_time
            else:
                time = np.arange(0, value.shape[1])
        times[key] = time

        # the plotting functions work with numpy arrays
        arrays[key] = value.values if isinstance(value, xr.DataArray) else value

    if all(time is None for time in times.values()):
        _logger.info("no time dimension found in results")
    return times, arrays


def group_results(
    experiments: pd.DataFrame,
    outcomes: dict[str, npt.NDArray],
    group_by: str,
    grouping_specifiers,
    grouping_labels: list[str],
) -> dict:
    """Helper function that takes the experiments and results and returns a list based on groupoing.

    Each element in the dictionary contains the experiments
    and results for a particular group, the key is the grouping specifier.

    Parameters
    ----------
    experiments : DataFrame
    outcomes : dict
    group_by : str
               The column in the experiments array to which the grouping
               specifiers apply. If the name is'index' it is assumed that the
               grouping specifiers are valid indices for numpy.ndarray.
    grouping_specifiers : iterable
                    An iterable of grouping specifiers. A grouping
                    specifier is a unique identifier in case of grouping by
                    categorical uncertainties. It is a tuple in case of
                    grouping by a parameter uncertainty. In this cose, the code
                    treats the tuples as half open intervals, apart from the
                    last entry, which is treated as closed on both sides.
                    In case of 'index', the iterable should be a dictionary
                    with the name for each group as key and the value being a
                    valid index for numpy.ndarray.

    Returns
    -------
    dict
        A dictionary with the experiments and results for each group, the
        grouping specifier is used as key

    ..note:: In case of grouping by parameter uncertainty, the list of
             grouping specifiers is sorted. The traversal assumes half open
             intervals, where the upper limit of each interval is open, except
             for the last interval which is closed.

    """
    groups = {}
    if group_by != "index":
        column_to_group_by = experiments.loc[:, group_by]

    for label, specifier in zip(grouping_labels, grouping_specifiers):
        if isinstance(specifier, tuple):
            # the grouping is a continuous uncertainty
            lower_limit, upper_limit = specifier

            # check whether it is the last grouping specifier
            if grouping_specifiers.index(specifier) == len(grouping_specifiers) - 1:
                # last case

                logical = (column_to_group_by >= lower_limit) & (
                    column_to_group_by <= upper_limit
                )
            else:
                logical = (column_to_group_by >= lower_limit) & (
                    column_to_group_by < upper_limit
                )
        elif group_by == "index":
            # the grouping is based on indices
            logical = specifier
        else:
            # the grouping is an integer or categorical uncertainty
            logical = column_to_group_by == specifier

        group_outcomes = {}
        for key, value in outcomes.items():
            value = value[logical]  # noqa: PLW2901
            group_outcomes[key] = value
        groups[label] = (experiments.loc[logical, :], group_outcomes)

    return groups


def make_continuous_grouping_specifiers(
    array: npt.NDArray, nr_of_groups: int = 5
) -> list[tuple[float, float]]:
    """Helper function for discretizing a continuous array.

    By default, the array is split into 5 equally wide intervals.

    Parameters
    ----------
    array : ndarray
            a 1-d array that is to be turned into discrete intervals.
    nr_of_groups : int, optional

    Returns
    -------
    list of tuples
        list of tuples with the lower and upper bound of the intervals.


    .. note:: this code only produces intervals. :func:`group_results` uses
              these intervals in half-open fashion, apart from the last
              interval: [a, b), [b,c), [c,d]. That is, both the end point
              and the start point of the range of the continuous array are
              included.

    """
    minimum = np.min(array)
    maximum = np.max(array)
    # linspace ensures the first and last limit are exactly the minimum and
    # maximum, which is not guaranteed when adding up steps
    limits = np.linspace(minimum, maximum, nr_of_groups + 1)
    a = [(limits[i], limits[i + 1]) for i in range(nr_of_groups)]
    return a


def prepare_pairs_data(
    experiments: pd.DataFrame,
    outcomes: dict[str, npt.NDArray],
    outcomes_to_show: list[str] | None = None,
    group_by: str | None = None,
    grouping_specifiers=None,
    point_in_time: int = -1,
    filter_scalar: bool = True,
):
    """Helper function to prepare the data for pairs plotting.

    Parameters
    ----------
    results : tuple
    outcomes_to_show : list of str, optional. Both None and an empty list indicate that all outcomes should be shown.
    group_by : str, optional
    grouping_specifiers : iterable, optional
    point_in_time : int, optional
                    a value on the time axis, or -1 for the end state. If None,
                    all time steps are kept.
    filter_scalar : bool, optional

    """
    if outcomes_to_show is not None:
        if not isinstance(outcomes_to_show, list):
            raise TypeError(
                f"For pair-wise plotting multiple outcomes need to be provided.\n"
                f"outcomes_to_show must be a list of strings or None, instead of a {type(outcomes_to_show)}"
            )
        elif len(outcomes_to_show) == 1:
            raise ValueError(
                f"Only {len(outcomes_to_show)} outcome provided, at least two are needed for pair-wise plotting."
            )

    experiments, outcomes, outcomes_to_show, time, grouping_labels = prepare_data(
        experiments,
        None,
        outcomes,
        outcomes_to_show,
        group_by,
        grouping_specifiers,
        filter_scalar,
    )

    def filter_outcomes(outcomes, point_in_time):
        """Helper function for filtering outcomes."""
        new_outcomes = {}
        for key, value in outcomes.items():
            if len(value.shape) == 2:
                index = point_in_time
                if index != -1:
                    # each outcome has its own time index
                    indices = np.flatnonzero(time[key] == point_in_time)
                    if indices.size == 0:
                        raise ValueError(
                            f"point_in_time {point_in_time} is not a time step "
                            f"of outcome '{key}'"
                        )
                    index = indices[0]
                new_outcomes[key] = value[:, index]
            else:
                new_outcomes[key] = value
        return new_outcomes

    if point_in_time is not None:
        if group_by:
            new_outcomes = {}
            for key, value in outcomes.items():
                new_outcomes[key] = filter_outcomes(value, point_in_time)
            outcomes = new_outcomes
        else:
            outcomes = filter_outcomes(outcomes, point_in_time)
    return experiments, outcomes, outcomes_to_show, grouping_labels


def prepare_data(
    experiments: pd.DataFrame,
    experiments_to_show: npt.NDArray | None,
    outcomes: dict[str, npt.NDArray],
    outcomes_to_show: str | list[str] | None = None,
    group_by: str | None = None,
    grouping_specifiers=None,
    filter_scalar: bool = True,
):
    """Helper function for preparing datasets prior to plotting.

    Parameters
    ----------
    experiments : DataFrame
    experiments_to_show : ndarray
    outcomes : dict
               the outcomes as numpy arrays or DataArrays
    outcomes_to_show : list of str, optional
    group_by : str, optional
    grouping_specifiers : iterable, optional
    filter_scalar : bool, optional

    Returns
    -------
    experiments : DataFrame
    outcomes : dict
               the outcomes as numpy arrays, grouped if group_by is used
    outcomes_to_show : list of str
    time : dict
           the time index for each outcome, see determine_time_indices
    grouping_labels : list

    """
    experiments = experiments.copy()
    outcomes = copy.deepcopy(outcomes)

    time, outcomes = determine_time_indices(outcomes)

    if experiments_to_show is not None:
        experiments = experiments.loc[experiments_to_show, :]

        for k, v in outcomes.items():
            outcomes[k] = v[experiments_to_show]

    # remove outcomes that are not to be shown
    if outcomes_to_show:
        temp_outcomes = {}
        if isinstance(outcomes_to_show, str):
            outcomes_to_show = [outcomes_to_show]

        for entry in outcomes_to_show:
            temp_outcomes[entry] = outcomes[entry]
        outcomes = temp_outcomes

    # filter the outcomes to exclude scalar values
    if filter_scalar:
        outcomes = filter_scalar_outcomes(outcomes)

    for key, value in outcomes.items():
        if value.ndim > 2:
            raise EMAError(
                f"outcome '{key}' has {value.ndim} dimensions, while only time "
                f"series with the dimensions (experiment, time) can be shown. "
                f"Reduce it first, e.g., by taking the mean over the replications"
            )
    if not outcomes_to_show:
        outcomes_to_show = list(outcomes.keys())

    # group the data if desired
    if group_by:
        if not grouping_specifiers:
            # no grouping specifier, so infer from the data
            if group_by == "index":
                raise EMAError(
                    "No grouping specifiers provided while trying to group on index"
                )
            else:
                column_to_group_by = experiments[group_by]
                is_continuous = pd.api.types.is_numeric_dtype(
                    column_to_group_by
                ) and not pd.api.types.is_bool_dtype(column_to_group_by)
                if (
                    pd.api.types.is_integer_dtype(column_to_group_by)
                    and column_to_group_by.nunique() <= 5
                ):
                    is_continuous = False  # one group for each value
                if is_continuous:
                    # split into the default number of intervals, and leave out
                    # those without experiments
                    grouping_specifiers = make_continuous_grouping_specifiers(
                        column_to_group_by
                    )
                    limits = [lower for lower, _ in grouping_specifiers]
                    used = np.searchsorted(limits, column_to_group_by, side="right")
                    grouping_specifiers = [
                        grouping_specifiers[i] for i in np.unique(used - 1)
                    ]
                else:
                    grouping_specifiers = set(column_to_group_by)
            grouping_labels = grouping_specifiers = sorted(grouping_specifiers)
        else:
            if isinstance(grouping_specifiers, str):
                grouping_specifiers = [grouping_specifiers]
                grouping_labels = grouping_specifiers
            elif isinstance(grouping_specifiers, dict):
                grouping_labels = sorted(grouping_specifiers.keys())
                grouping_specifiers = [
                    grouping_specifiers[key] for key in grouping_labels
                ]
            else:
                grouping_labels = grouping_specifiers

        outcomes = group_results(
            experiments, outcomes, group_by, grouping_specifiers, grouping_labels
        )

        new_outcomes = {}
        for key, value in outcomes.items():
            new_outcomes[key] = value[1]
        outcomes = new_outcomes
    else:
        grouping_labels = []

    return experiments, outcomes, outcomes_to_show, time, grouping_labels


def do_titles(
    ax: matplotlib.axes.Axes, titles: dict[str, str] | None, outcome: str
) -> None:
    """Helper function for setting the title on an ax.

    Parameters
    ----------
    ax : axes instance
    titles : dict
             a dict which maps outcome names to titles
    outcome : str
              the outcome plotted in the ax.

    """
    if isinstance(titles, dict):
        if not titles:
            ax.set_title(outcome)
        else:
            try:
                ax.set_title(titles[outcome])
            except KeyError:
                _logger.warning(
                    f"KeyError in do_titles, no title provided for outcome `{outcome}`"
                )
                ax.set_title(outcome)


def do_ylabels(
    ax: matplotlib.axes.Axes, ylabels: dict[str, str] | None, outcome: str
) -> None:
    """Helper function for setting the y labels on an ax.

    Parameters
    ----------
    ax : axes instance
    titles : dict
             a dict which maps outcome names to y labels
    outcome : str
              the outcome plotted in the ax.

    """
    if isinstance(ylabels, dict):
        if not ylabels:
            ax.set_ylabel(outcome)
        else:
            try:
                ax.set_ylabel(ylabels[outcome])
            except KeyError:
                _logger.warning(
                    f"KeyError in do_ylabels, no ylabel provided for outcome `{outcome}`"
                )
                ax.set_ylabel(outcome)


def make_grid(
    outcomes_to_show: list[str], density: bool = False
) -> tuple[matplotlib.figure.Figure, gridspec.GridSpec]:
    """Helper function for making the grid that specifies the size and location of all axes.

    Parameters
    ----------
    outcomes_to_show : list of str
                       the list of outcomes to show
    density: boolean : bool, optional

    """
    # make the plotting grid
    if density:
        grid = gridspec.GridSpec(len(outcomes_to_show), 2, width_ratios=[4, 1])
    else:
        grid = gridspec.GridSpec(len(outcomes_to_show), 1)
    grid.update(wspace=0.1, hspace=0.4)

    figure = plt.figure()
    return figure, grid


def get_color(index: int):
    """Helper function for cycling over color list.

    Useful if the number of items is higher than the length of the color list.
    """
    corrected_index = index % len(COLOR_LIST)
    return COLOR_LIST[corrected_index]
