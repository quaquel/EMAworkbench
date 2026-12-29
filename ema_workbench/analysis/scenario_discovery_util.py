"""Scenario discovery utilities used by both :mod:`cart` and :mod:`prim`."""

import abc
import enum
import itertools
import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Literal

import matplotlib as mpl
import matplotlib.colors as colors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import seaborn as sns
from mpl_toolkits.axes_grid1 import host_subplot  # @UnresolvedImports

from ..util import EMAError, get_module_logger
from .plotting_util import COLOR_LIST, make_legend

# Created on May 24, 2015
#
# .. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>

__all__ = ["Rule", "RuleInductionType"]

_logger = get_module_logger(__name__)


class RuleInductionType(enum.Enum):
    """Enum for types of rule induction."""

    REGRESSION = "regression"
    """constant indicating regression mode"""

    BINARY = "binary"
    """constant indicating binary classification mode. This is the most
    common used mode in scenario discovery"""

    CLASSIFICATION = "classification"
    """constant indicating classification mode"""


def _get_sorted_box_lims(boxes, box_init):
    """Sort the uncertainties for each box in boxes based on a normalization given box_init.

    Unrestricted dimensions are dropped. The sorting is based on the normalization
    of the first box in boxes.

    Parameters
    ----------
    boxes : list of DataFrames
    box_init : DataFrmae

    Returns
    -------
    tuple
        with the sorted boxes, and the list of restricted uncertainties

    """
    # determine the uncertainties that are being restricted
    # in one or more boxes
    uncs = set()
    for box in boxes:
        us = _determine_restricted_dims(box, box_init)
        uncs = uncs.union(us)
    uncs = np.asarray(list(uncs))

    # normalize the range for the first box
    box_lim = boxes[0]
    nbl = _normalize(box_lim, box_init, uncs)
    box_size = nbl[:, 1] - nbl[:, 0]

    # sort the uncertainties based on the normalized size of the
    # restricted dimensions
    uncs = uncs[np.argsort(box_size)]
    box_lims = list(boxes)

    return box_lims, uncs.tolist()


def _drop_uninformative_columns(
    x: pd.DataFrame, exclude: tuple[str, ...] = ("scenario",)
) -> pd.DataFrame:
    """Drop columns that cannot be used to describe a subset of the experiments.

    Drops the columns named in exclude (by default the scenario id column),
    and any column with fewer than two distinct values, numeric or not.
    Missing values count as a value, so a column with a single value and
    missing values is kept, while an entirely missing column is dropped.
    Every dropped column with fewer than two distinct values is logged at
    info level.

    Parameters
    ----------
    x : DataFrame
    exclude : tuple of str, optional
              columns to drop if present

    Returns
    -------
    DataFrame
        a new DataFrame without the dropped columns

    Raises
    ------
    EMAError
        if no column is left

    """
    x = x.drop(columns=[c for c in exclude if c in x.columns])
    constant = [c for c in x.columns if x[c].nunique(dropna=False) < 2]
    for column in constant:
        _logger.info(
            f"column {column} dropped from analysis because it has fewer than "
            "two distinct values"
        )
    x = x.drop(columns=constant)
    if x.shape[1] == 0:
        raise EMAError("no column with at least two distinct values left to analyze")
    return x


def _make_box(x):
    """Make a box that encompasses all the data.

    Parameters
    ----------
    x : DataFrame

    Returns
    -------
    DataFrame


    """
    # x.select_dtypes(np.number)

    def limits(x):
        if pd.api.types.is_numeric_dtype(x.dtype):  # @UndefinedVariable
            return pd.Series([x.min(), x.max()])
        else:
            return pd.Series([set(x), set(x)])

    return x.apply(limits)


def _normalize(box_lim, box_init, uncertainties):
    """Normalize the given box lim to the unit interval.

    The limits are  derived from box init for the specified uncertainties.

    Categorical uncertainties are normalized based on fractionated. So
    value specifies the fraction of categories in the box_lim.

    Parameters
    ----------
    box_lim : DataFrame
    box_init :  DataFrame
    uncertainties : list of strings
                    valid names of columns that exist in both DataFrames

    Returns
    -------
    ndarray
        a numpy array of the shape (2, len(uncertainties) with the
        normalized box limits.


    """
    # normalize the range for the first box
    norm_box_lim = np.zeros((len(uncertainties), box_lim.shape[0]))

    for i, u in enumerate(uncertainties):
        dtype = box_lim[u].dtype
        if dtype == np.dtype(object):
            nu = len(box_lim.loc[0, u]) / len(box_init.loc[0, u])
            nl = 0
        else:
            lower, upper = box_lim.loc[:, u]
            dif = box_init.loc[1, u] - box_init.loc[0, u]
            a = 1 / dif
            b = -1 * box_init.loc[0, u] / dif
            nl = a * lower + b
            nu = a * upper + b
        norm_box_lim[i, :] = nl, nu
    return norm_box_lim


def _determine_restricted_dims(
    box_limits: pd.DataFrame, box_init: pd.DataFrame
) -> np.ndarray:
    """Returns a list of dimensions that is restricted.

    Parameters
    ----------
    box_limits : pd.DataFrame
    box_init : pd.DataFrame

    Returns
    -------
    np.ndarray

    """
    cols = box_init.columns.values
    restricted_dims = cols[
        np.logical_not(np.all(box_init.values == box_limits.values, axis=0))
    ]
    #     restricted_dims = [column for column in box_init.columns if not
    #            np.all(box_init[column].values == box_limits[column].values)]
    return restricted_dims


def _determine_nr_restricted_dims(
    box_lims: pd.DataFrame, box_init: pd.DataFrame
) -> int:
    """Determine the number of restricted dimensions of a box.

    Parameters
    ----------
    box_lims : DataFrame
               a specific box limit
    box_init : DataFrame
               the initial box containing all data points


    Returns
    -------
    int

    """
    return _determine_restricted_dims(box_lims, box_init).shape[0]


def _compare(a, b):
    """Compare two boxes to see which restrictions are the same or not."""
    dtypes_desc = a.dtype.descr
    logical = np.ones((len(dtypes_desc)), dtype=bool)
    for i, entry in enumerate(dtypes_desc):
        name = entry[0]
        logical[i] = (
            logical[i] & (a[name][0] == b[name][0]) & (a[name][1] == b[name][1])
        )
    return logical


def _in_box(x, boxlim):
    """Check which data is inside the boxlims.

    Returns the boolean index indicated which data points are inside
    and which are outside the given box_lims

    Parameters
    ----------
    x : pd.DataFrame
    boxlim : pd.DataFrame

    Returns
    -------
    ndarray
        boolean 1D array

    Raises
    ------
    Attribute error if not numbered columns are not pandas
    category dtype

    """
    number_like = [np.number, np.bool]
    x_numbered = x.select_dtypes(number_like)
    boxlim_numbered = boxlim.select_dtypes(number_like)
    logical = (boxlim_numbered.loc[0, :].values <= x_numbered.values) & (
        x_numbered.values <= boxlim_numbered.loc[1, :].values
    )
    logical = logical.all(axis=1)

    # TODO:: how to speed this up

    for column, values in x.select_dtypes(exclude=number_like).items():
        entries = boxlim.loc[0, column]
        not_present = set(values.cat.categories.values) - entries

        if not_present:
            # what other options do we have here....
            l = pd.isnull(x[column].cat.remove_categories(list(entries)))  # noqa: E741
            logical = l & logical
    return logical


def _in_box_new_data(
    x: pd.DataFrame, box_lim: pd.DataFrame, box_init: pd.DataFrame
) -> np.ndarray:
    """Check which data is inside a box that was found on other data.

    In contrast to :func:`_in_box`, only limits that differ from box_init are
    used. The other limits are the extremes of the data the box was found on,
    not restrictions, so new data can lie outside them. Columns are matched by
    name.

    Parameters
    ----------
    x : DataFrame
    box_lim : DataFrame
    box_init : DataFrame

    Returns
    -------
    ndarray
        boolean 1D array

    Raises
    ------
    ValueError
        if a restricted column is missing in x

    """
    restricted_dims = _determine_restricted_dims(box_lim, box_init)
    missing = [dim for dim in restricted_dims if dim not in x.columns]
    if missing:
        raise ValueError(f"x is missing columns that are restricted: {missing}")

    logical = np.ones(x.shape[0], dtype=bool)
    for dim in restricted_dims:
        lower, upper = box_lim[dim]
        if isinstance(lower, set):
            logical &= x[dim].isin(lower).to_numpy()
            continue

        # missing values are never inside a restriction, as in _in_box
        if lower != box_init.loc[0, dim]:
            logical &= (x[dim] >= lower).to_numpy()
        if upper != box_init.loc[1, dim]:
            logical &= (x[dim] <= upper).to_numpy()
    return logical


def _extract_tree_boxes(
    clf,
    x: pd.DataFrame,
    feature_names: list[str],
    dummies_map: dict[str, dict[str, object]] | None = None,
    sep: str = "!?!",
    merge_key: Callable[[int], Hashable] | None = None,
) -> list[tuple[int, pd.DataFrame]]:
    """Extract box limits from a fitted scikit-learn decision tree.

    The tree is walked top-down. Box limits use closed intervals, following the
    convention of the rest of the workbench: the left child of a split
    x <= threshold gets upper limit threshold, the right child gets lower
    limit threshold. For integer (and boolean) columns the limits are rounded
    to the nearest admissible integers (floor for an upper limit, ceil for a
    lower limit), so the boxes of different leaves do not overlap.

    Categorical columns are expected to be dummy encoded as
    ``f"{column}{sep}{category}"`` (as done by pd.get_dummies). The left child
    of a split on a dummy excludes the category, the right child keeps only
    that category.

    Parameters
    ----------
    clf : fitted DecisionTreeClassifier or DecisionTreeRegressor
    x : DataFrame
        the (unencoded) data the tree describes; used for the initial box and
        the column dtypes
    feature_names : list of str
                    the names of the features the tree was fitted on, in order
    dummies_map : dict, optional
                  for each categorical column, a mapping from the string of a
                  category (as it appears in the dummy column name) to the
                  category itself
    sep : str, optional
          separator between column name and category in dummy column names
    merge_key : callable, optional
                maps a leaf node id to a key. If given, a subtree whose leaves
                all share the same key is returned as a single box, at the
                root of that subtree. Leaves whose key is None are never
                merged with other leaves.

    Returns
    -------
    list of tuples
        (node id, box limits) in depth-first order, left before right. Without
        merge_key there is one entry per leaf, in the same order as the leaf
        ids of the tree.

    """
    tree_ = clf.tree_
    left, right = tree_.children_left, tree_.children_right
    box_init = _make_box(x)
    dummies_map = {} if dummies_map is None else dummies_map
    integer_like = {
        c
        for c in x.columns
        if pd.api.types.is_integer_dtype(x[c].dtype)
        or pd.api.types.is_bool_dtype(x[c].dtype)
    }

    # common key per subtree (only needed when merging)
    unmerged = object()
    keys: dict[int, object] = {}

    def assign_keys(node: int) -> object:
        if left[node] == -1:
            keys[node] = merge_key(node)
        else:
            key_left, key_right = assign_keys(left[node]), assign_keys(right[node])
            keys[node] = (
                key_left
                if key_left is not unmerged
                and key_left is not None
                and key_left == key_right
                else unmerged
            )
        return keys[node]

    if merge_key is not None:
        assign_keys(0)

    def make_box_lims(limits: dict[str, list]) -> pd.DataFrame:
        box = pd.DataFrame({c: list(v) for c, v in limits.items()})
        for c in box.columns:
            if c in integer_like or pd.api.types.is_numeric_dtype(box_init[c].dtype):
                box[c] = box[c].astype(box_init[c].dtype)
        return box

    boxes: list[tuple[int, pd.DataFrame]] = []

    def walk(node: int, limits: dict[str, list]) -> None:
        is_leaf = left[node] == -1
        if is_leaf or (merge_key is not None and keys[node] is not unmerged):
            boxes.append((node, make_box_lims(limits)))
            return

        feature = feature_names[tree_.feature[node]]
        threshold = tree_.threshold[node]
        limits_left = dict(limits)
        limits_right = dict(limits)

        if feature in box_init.columns:
            lower, upper = limits[feature]
            if feature in integer_like:
                limits_left[feature] = [lower, min(upper, math.floor(threshold))]
                limits_right[feature] = [max(lower, math.ceil(threshold)), upper]
            else:
                limits_left[feature] = [lower, min(upper, threshold)]
                limits_right[feature] = [max(lower, threshold), upper]
        else:
            column, category = feature.split(sep, 1)
            category = dummies_map[column][category]
            categories = limits[column][0]
            excluded = categories - {category}  # dummy <= 0.5: not this category
            kept = categories & {category}  # dummy > 0.5: this category
            limits_left[column] = [excluded, excluded]
            limits_right[column] = [kept, kept]

        walk(left[node], limits_left)
        walk(right[node], limits_right)

    initial = {
        c: (
            [set(box_init.at[0, c]), set(box_init.at[0, c])]
            if c not in integer_like and not pd.api.types.is_numeric_dtype(box_init[c])
            else [box_init.at[0, c], box_init.at[1, c]]
        )
        for c in box_init.columns
    }
    walk(0, initial)
    return boxes


def _compute_purity(counts: np.ndarray) -> float:
    """Normalized entropy based purity of a class composition.

    purity = 1 - H(p) / log(K), with p the class shares and K the number of
    classes: 1 if all members are of one class, 0 for a uniform composition.

    Parameters
    ----------
    counts : 1D array like
             number of members per class

    Returns
    -------
    float

    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if counts.size < 2 or total == 0:
        return 1.0
    p = counts[counts > 0] / total
    return float(1 + np.sum(p * np.log(p)) / np.log(counts.size))


def _determine_effective_restricted_dims(
    x: pd.DataFrame,
    boxes: list[pd.DataFrame],
    box_init: pd.DataFrame,
    tolerance: float = 0.0,
) -> list[str]:
    """Determine the dimensions that actually shape the union of boxes.

    In contrast to :func:`_determine_restricted_dims`, which checks whether a
    box limit differs from the initial box, this checks whether the limit
    matters for which data points are inside the union of the boxes. A
    dimension restricted by some box is dropped if resetting it to the
    initial box limits in every box changes the membership of at most
    tolerance times the number of points inside the union. This filters
    dimensions on which, for instance, a tree split without the split
    mattering for the union of boxes, as well as near vacuous limits.

    Parameters
    ----------
    x : DataFrame
    boxes : list of DataFrame
            box limits
    box_init : DataFrame
    tolerance : float, optional
                share of points inside the union whose membership may change

    Returns
    -------
    list of str
        the effectively restricted dimensions, in the column order of x

    """
    if not boxes:
        return []

    candidates = set()
    for box in boxes:
        candidates.update(_determine_restricted_dims(box, box_init))

    def membership(boxes_: list[pd.DataFrame]) -> np.ndarray:
        inside = np.zeros(x.shape[0], dtype=bool)
        for box in boxes_:
            inside |= np.asarray(_in_box(x, box))
        return inside

    base = membership(boxes)
    allowed = tolerance * max(int(base.sum()), 1)

    restricted = []
    for column in x.columns:
        if column not in candidates:
            continue
        relaxed = []
        for box in boxes:
            box = box.copy()  # noqa: PLW2901
            box[column] = box_init[column].values
            relaxed.append(box)
        if np.sum(membership(relaxed) != base) > allowed:
            restricted.append(column)
    return restricted


# ---------------------------------------------------------------------------
# Rules: a set of tree leaves as one factored logical expression
#
# An expression is True, False, an _Interval, a _Membership, an _And or an _Or.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Interval:
    """Closed interval condition lower <= x <= upper on a numeric column.

    kind is "float", "integer", or "boolean"; integer and boolean intervals
    that are adjacent (upper + 1 == lower) are merged when united.
    """

    column: str
    lower: float = -np.inf
    upper: float = np.inf
    kind: str = "float"


@dataclass(frozen=True)
class _Membership:
    """Condition x in categories on a categorical column.

    all_categories holds every category of the column, so a membership that
    covers all of them can be recognized as no restriction.
    """

    column: str
    categories: frozenset
    all_categories: frozenset


@dataclass(frozen=True)
class _And:
    terms: tuple


@dataclass(frozen=True)
class _Or:
    terms: tuple


def _is_condition(term) -> bool:
    return isinstance(term, _Interval | _Membership)


def _intersect_conditions(terms: list) -> list | bool:
    """Merge conditions on the same column (intersection); False if empty."""
    merged: dict[str, _Interval | _Membership] = {}
    rest = []
    for term in terms:
        if not _is_condition(term):
            rest.append(term)
            continue
        condition = term
        if term.column in merged:
            m = merged[term.column]
            if isinstance(term, _Interval):
                condition = _Interval(
                    term.column,
                    max(m.lower, term.lower),
                    min(m.upper, term.upper),
                    term.kind,
                )
                if condition.lower > condition.upper:
                    return False
            else:
                condition = _Membership(
                    term.column, m.categories & term.categories, term.all_categories
                )
                if not condition.categories:
                    return False
        merged[term.column] = condition
    conditions = [c for c in merged.values() if not _is_unrestricted(c)]
    return conditions + rest


def _is_unrestricted(condition) -> bool:
    if isinstance(condition, _Interval):
        return not np.isfinite(condition.lower) and not np.isfinite(condition.upper)
    return condition.categories >= condition.all_categories


def _unite_conditions(terms: list) -> list | bool:
    """Merge conditions on the same column (union); True if one is unrestricted."""
    by_column: dict[str, list] = {}
    rest = []
    for t in terms:
        if _is_condition(t):
            by_column.setdefault(t.column, []).append(t)
        else:
            rest.append(t)

    conditions = []
    for column, cs in by_column.items():
        if isinstance(cs[0], _Membership):
            categories = frozenset().union(*(c.categories for c in cs))
            conditions.append(_Membership(column, categories, cs[0].all_categories))
            continue
        cs = sorted(cs, key=lambda c: c.lower)  # noqa: PLW2901
        gap = 0 if cs[0].kind == "float" else 1  # adjacent integers touch
        current = cs[0]
        for c in cs[1:]:
            if c.lower <= current.upper + gap:
                current = _Interval(
                    column, current.lower, max(current.upper, c.upper), c.kind
                )
            else:
                conditions.append(current)
                current = c
        conditions.append(current)
    if any(_is_unrestricted(c) for c in conditions):
        return True
    return conditions + rest


def _count_conditions(expression) -> int:
    if expression is True or expression is False:
        return 0
    if _is_condition(expression):
        return 1
    return sum(_count_conditions(t) for t in expression.terms)


def _make_and(*terms):
    flat = []
    for t in terms:
        if t is False:
            return False
        if t is True:
            continue
        flat.extend(t.terms if isinstance(t, _And) else [t])
    flat = _intersect_conditions(flat)
    if flat is False:
        return False
    # distribute a condition over an OR when that does not lengthen the rule:
    # c AND (A OR B) -> (c AND A) OR (c AND B), worthwhile when c merges with
    # conditions on the same column inside A and B
    for c in [t for t in flat if _is_condition(t)]:
        for alternatives in [t for t in flat if isinstance(t, _Or)]:
            pushed = _make_or(*[_make_and(c, a) for a in alternatives.terms])
            if _count_conditions(pushed) <= _count_conditions(alternatives):
                rest = [t for t in flat if t is not c and t is not alternatives]
                return _make_and(*rest, pushed)
    if not flat:
        return True
    return flat[0] if len(flat) == 1 else _And(tuple(flat))


def _make_or(*terms):
    flat = []
    for t in terms:
        if t is True:
            return True
        if t is False:
            continue
        flat.extend(t.terms if isinstance(t, _Or) else [t])
    flat = _unite_conditions(flat)
    if flat is True:
        return True
    if not flat:
        return False
    return flat[0] if len(flat) == 1 else _Or(tuple(flat))


def _evaluate_expression(expression, x: pd.DataFrame) -> np.ndarray:
    if expression is True or expression is False:
        return np.full(x.shape[0], expression)
    if isinstance(expression, _Interval):
        values = x[expression.column].to_numpy()
        return (values >= expression.lower) & (values <= expression.upper)
    if isinstance(expression, _Membership):
        return x[expression.column].isin(expression.categories).to_numpy()
    parts = [_evaluate_expression(t, x) for t in expression.terms]
    if isinstance(expression, _And):
        return np.logical_and.reduce(parts)
    return np.logical_or.reduce(parts)


def _format_value(value, kind: str) -> str:
    if kind == "boolean":
        return str(bool(value))
    if kind == "integer":
        return str(int(value))
    return f"{value:.3g}"


def _format_expression(expression, top: bool = True) -> str:
    if expression is True:
        return "TRUE (entire space)"
    if expression is False:
        return "FALSE (empty)"
    if isinstance(expression, _Membership):
        categories = ", ".join(sorted(str(c) for c in expression.categories))
        return f"{expression.column} in {{{categories}}}"
    if isinstance(expression, _Interval):
        c, lower, upper = expression.column, expression.lower, expression.upper
        if expression.kind == "boolean":
            # a restricted boolean holds a single value
            return f"{c} == {bool(lower >= 1)}"
        if np.isfinite(lower) and np.isfinite(upper):
            lo = _format_value(lower, expression.kind)
            if lower == upper:
                return f"{c} == {lo}"
            return f"{lo} <= {c} <= {_format_value(upper, expression.kind)}"
        if np.isfinite(lower):
            return f"{c} >= {_format_value(lower, expression.kind)}"
        return f"{c} <= {_format_value(upper, expression.kind)}"
    if isinstance(expression, _And):
        return " AND ".join(_format_expression(t, top=False) for t in expression.terms)
    parts = [_format_expression(t, top=False) for t in expression.terms]
    if top:
        return "\n".join(("   " if i == 0 else "OR ") + p for i, p in enumerate(parts))
    return "(" + " OR ".join(parts) + ")"


def _collect_columns(expression) -> set[str]:
    if expression is True or expression is False:
        return set()
    if _is_condition(expression):
        return {expression.column}
    return set().union(*(_collect_columns(t) for t in expression.terms))


@dataclass(frozen=True)
class Rule:
    """A region of the input space as one factored logical rule.

    Typically the union of the boxes of a set of tree leaves, written with
    shared conditions factored out, e.g.
    ``a <= 0.3 AND (b <= 0.5 OR c >= 0.2)``. Conditions use closed intervals,
    consistent with box limits.

    Use :func:`str` for a readable version (top-level alternatives on
    separate lines).
    """

    _expression: object = field(repr=False)

    @property
    def length(self) -> int:
        """Number of conditions in the rule; an interval on one input counts as one."""
        return _count_conditions(self._expression)

    @property
    def dimensions(self) -> list[str]:
        """The inputs the rule restricts, sorted by name."""
        return sorted(_collect_columns(self._expression))

    def evaluate(self, x: pd.DataFrame) -> np.ndarray:
        """Return a boolean array indicating which rows of x satisfy the rule."""
        return _evaluate_expression(self._expression, x)

    def __str__(self) -> str:
        """Return the rule with top-level alternatives on separate lines."""
        return _format_expression(self._expression)

    def __repr__(self) -> str:
        """Return the rule on a single line."""
        lines = _format_expression(self._expression).splitlines()
        return f"Rule({' '.join(line.strip() for line in lines)})"


def _build_tree_rule(
    clf,
    x: pd.DataFrame,
    x_encoded: np.ndarray,
    feature_names: list[str],
    target_leaves: set[int],
    dummies_map: dict[str, dict[str, object]] | None = None,
    sep: str = "!?!",
    tolerance: float = 0.0,
) -> Rule:
    """Write the union of a set of tree leaves as one factored rule.

    The rule is built bottom-up over the tree,
    rule(node) = (c AND rule(left)) OR (not c AND rule(right)),
    and simplified with exact identities: equal branches make the split
    irrelevant, a FALSE branch drops out, and c OR (not c AND g) = c OR g.
    Conditions on the same input are merged into one interval or category
    set, and a condition is distributed over an OR when that does not
    lengthen the rule.

    With tolerance > 0, a split is also dropped if replacing the node by one
    of its branches changes the membership of at most tolerance times the
    number of points in the target leaves. This removes near vacuous splits,
    e.g. thresholds close to the data bounds, or slivers between slightly
    different thresholds in different subtrees.

    Parameters
    ----------
    clf : fitted DecisionTreeClassifier or DecisionTreeRegressor
    x : DataFrame
        the unencoded data
    x_encoded : ndarray
                the data as the tree was fitted on (dummy encoded)
    feature_names : list of str
                    names of the columns of x_encoded
    target_leaves : set of int
                    the leaf node ids whose union the rule describes
    dummies_map : dict, optional
                  see :func:`_extract_tree_boxes`
    sep : str, optional
          see :func:`_extract_tree_boxes`
    tolerance : float, optional
                share of the points in the target leaves whose membership
                may change by dropping near vacuous splits

    Returns
    -------
    Rule

    """
    tree_ = clf.tree_
    left, right = tree_.children_left, tree_.children_right
    dummies_map = {} if dummies_map is None else dummies_map

    def kind_of(column: str) -> str:
        dtype = x[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            return "boolean"
        if pd.api.types.is_integer_dtype(dtype):
            return "integer"
        return "float"

    all_categories = {column: frozenset(x[column].unique()) for column in dummies_map}
    leaf_of_point = clf.apply(x_encoded)
    in_target = np.isin(leaf_of_point, list(target_leaves))
    allowed = tolerance * max(int(in_target.sum()), 1)

    def split_conditions(node: int):
        feature = feature_names[tree_.feature[node]]
        threshold = tree_.threshold[node]
        if feature in x.columns:
            kind = kind_of(feature)
            if kind == "float":
                return (
                    _Interval(feature, upper=threshold, kind=kind),
                    _Interval(feature, lower=threshold, kind=kind),
                )
            return (
                _Interval(feature, upper=math.floor(threshold), kind=kind),
                _Interval(feature, lower=math.ceil(threshold), kind=kind),
            )
        column, category = feature.split(sep, 1)
        category = dummies_map[column][category]
        everything = all_categories[column]
        return (
            _Membership(column, everything - {category}, everything),
            _Membership(column, frozenset({category}), everything),
        )

    def build(node: int, points: np.ndarray):
        if left[node] == -1:
            return node in target_leaves
        go_left = x_encoded[points, tree_.feature[node]] <= tree_.threshold[node]
        rule_left = build(left[node], points[go_left])
        rule_right = build(right[node], points[~go_left])
        if rule_left == rule_right:
            return rule_left

        c_left, c_right = split_conditions(node)
        if rule_left is True:
            exact = _make_or(c_left, rule_right)
        elif rule_right is True:
            exact = _make_or(c_right, rule_left)
        else:
            exact = _make_or(
                _make_and(c_left, rule_left), _make_and(c_right, rule_right)
            )

        if tolerance > 0 and points.size:
            # try dropping the split: one branch's rule for all points at this node
            x_node = x.iloc[points]
            truth = _evaluate_expression(exact, x_node)
            best = None
            for candidate in (rule_left, rule_right):
                mismatch = int(np.sum(_evaluate_expression(candidate, x_node) != truth))
                if mismatch <= allowed and (best is None or mismatch < best[0]):
                    best = (mismatch, candidate)
            if best is not None:
                return best[1]
        return exact

    return Rule(build(0, np.arange(x.shape[0])))


def _calculate_quasip(x, y, box, Hbox, Tbox):  # noqa: N803
    """Calculate quasi-p values.

    Parameters
    ----------
    x : DataFrame
    y : np.array
    box : DataFrame
    Hbox : int
    Tbox : int

    """
    logical = _in_box(x, box)
    yi = y[logical]

    # total nr. of cases in box with one restriction removed
    Tj = yi.shape[0]  # noqa: N806

    # total nr. of cases of interest in box with one restriction
    # removed
    Hj = np.sum(yi)  # noqa: N806

    p = Hj / Tj

    Hbox = int(Hbox)  # noqa: N806
    Tbox = int(Tbox)  # noqa: N806

    # force one sided
    qp = sp.stats.binomtest(Hbox, Tbox, p, alternative="greater")  # @UndefinedVariable

    return qp.pvalue


def _find_contiguous_ranges(codes: list[int]) -> list[tuple[int, int]]:
    """Contiguous runs of sorted integer codes as (first, last) pairs."""
    runs = []
    for code in sorted(codes):
        if runs and code == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], code)
        else:
            runs.append((code, code))
    return runs


def _project_box(
    boxlim: pd.DataFrame,
    column: str,
    mapping: dict[object, int] | None,
    pad: float,
) -> list[tuple[float, float]]:
    """The extent of a box on one axis, as a list of (low, high) intervals.

    mapping is None for a numeric column; for a categorical column it maps
    each category to its plotting code, and the box covers one interval per
    contiguous run of codes, padded by pad on either side.
    """
    if mapping is None:
        return [(float(boxlim.at[0, column]), float(boxlim.at[1, column]))]
    codes = [mapping[c] for c in boxlim.at[0, column]]
    return [(first - pad, last + pad) for first, last in _find_contiguous_ranges(codes)]


def _draw_union_outline(
    ax, rectangles: list[tuple[float, float, float, float]], **kwargs
) -> None:
    """Draw the outline of the union of axis-aligned rectangles (x0, x1, y0, y1).

    Builds the grid spanned by all rectangle edges, marks the covered cells,
    and draws only the edges between a covered and an uncovered cell, so the
    result is a single outline per connected region. kwargs are passed to
    LineCollection.
    """
    rectangles = [r for r in rectangles if r[1] > r[0] and r[3] > r[2]]
    if not rectangles:
        return
    xs = np.unique([v for r in rectangles for v in r[:2]])
    ys = np.unique([v for r in rectangles for v in r[2:]])
    x_centres, y_centres = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    covered = np.zeros((x_centres.size, y_centres.size), dtype=bool)
    for x0, x1, y0, y1 in rectangles:
        covered |= ((x_centres > x0) & (x_centres < x1))[:, None] & (
            (y_centres > y0) & (y_centres < y1)
        )[None, :]

    padded = np.pad(covered, 1)  # uncovered border, so outer edges are found
    segments = []
    for a, b in zip(*np.nonzero(covered)):
        pa, pb = a + 1, b + 1
        if not padded[pa - 1, pb]:
            segments.append([(xs[a], ys[b]), (xs[a], ys[b + 1])])
        if not padded[pa + 1, pb]:
            segments.append([(xs[a + 1], ys[b]), (xs[a + 1], ys[b + 1])])
        if not padded[pa, pb - 1]:
            segments.append([(xs[a], ys[b]), (xs[a + 1], ys[b])])
        if not padded[pa, pb + 1]:
            segments.append([(xs[a], ys[b + 1]), (xs[a + 1], ys[b + 1])])
    ax.add_collection(mpl.collections.LineCollection(segments, **kwargs))


def plot_pair_wise_scatter(
    x: pd.DataFrame,
    y: np.array,
    boxlim: pd.DataFrame | list[pd.DataFrame],
    box_init: pd.DataFrame,
    restricted_dims: list[str],
    diag: Literal["kde", "cdf", "regression", "hist"] | None = "kde",
    upper: Literal["scatter", "hexbin", "hist", "contour"] | None = "scatter",
    lower: Literal["scatter", "hexbin", "hist", "contour"] | None = "hist",
    fill_subplots=True,
    legend=True,
    *,
    outline: Literal["union", "boxes"] = "union",
    secondary_boxlims: list[pd.DataFrame] | None = None,
    box_color="red",
    palette=None,
    plot_kws: dict | None = None,
) -> sns.PairGrid:
    """Helper function for pair wise scatter plotting.

    Parameters
    ----------
    x : DataFrame
        the experiments
    y : numpy array
        the outcome of interest. A categorical outcome (a pandas Categorical,
        or strings) is shown with a discrete hue; the categories are plotted
        in their order, so the last category ends up on top.
    boxlim : DataFrame or list of DataFrame
             a boxlim, or the boxlims of several boxes that together describe
             one region (e.g., the boxes of the leaves of a tree)
    box_init : DataFrame
    restricted_dims : collection of strings
                      list of uncertainties that define the boxlims
    diag : string, optional
           Plot diagonal as kernel density estimate ('kde'),
           cumulative density function ('cdf'), regression ('regression'), or
           histogram ('hist'). Use 'hist' or 'cdf' for a categorical y.
           With 'hist', categorical uncertainties get one bar per category.
    upper, lower: string, optional
           Use either 'scatter', 'contour', hexbin, or 'hist' (bivariate
           histogram) plots for upper and lower triangles. Upper triangle
           can also be 'none' to eliminate redundancy. Legend uses
           lower triangle style for markers.
    fill_subplots: Boolean, optional
                   if True, subplots are resized to fill their respective axes.
                   This removes unnecessary whitespace, but may be undesirable
                   for some variable combinations.
    legend: Boolean, optional
    outline : {"union", "boxes"}, optional
              with several boxes, draw the outline of their union in each
              panel, or every box separately. For a single box both are the
              same.
    secondary_boxlims : list of DataFrame, optional
                        boxes of a second region, drawn as a dashed grey
                        outline (e.g., a region where no outcome dominates)
    box_color : color, optional
                color of the box outline
    palette : optional
              passed to seaborn as the hue palette, e.g. a dict mapping each
              category of y to a color
    plot_kws : dict, optional
               keyword arguments for the scatter plots, e.g. marker size.
               Above 1000 points, marker size and transparency shrink with
               the number of points n, by a factor sqrt(1000 / n), so large
               ensembles do not overplot; s and alpha in plot_kws take
               precedence.

    Returns
    -------
    seaborn PairGrid

    Notes
    -----
    Each panel shows the projection of the region onto two dimensions. The
    projection of a union of boxes is the union of the projected boxes, so
    boxes that differ only in dimensions outside a panel merge into one
    region there.

    """
    boxlims = [boxlim] if isinstance(boxlim, pd.DataFrame) else list(boxlim)
    secondary_boxlims = [] if secondary_boxlims is None else list(secondary_boxlims)
    plot_kws = {} if plot_kws is None else plot_kws

    x = x[restricted_dims]
    data = x.copy()

    categorical_columns = data.select_dtypes("category").columns.values
    categorical_mappings = {}  # code -> category, for the tick labels
    category_codes = {}  # category -> code, for drawing the boxes
    for column in categorical_columns:
        # reorder categorical data so that the categories that are part of
        # the box(es) come first, so a single box is a single rectangle
        categories_all = box_init.at[0, column]
        categories_inbox = []
        for box in boxlims:
            categories_inbox += [
                c for c in box.at[0, column] if c not in categories_inbox
            ]
        missing = [c for c in categories_all if c not in categories_inbox]
        categories = categories_inbox + missing

        data[column] = data[column].cat.set_categories(categories)

        # keep the mapping for updating ticklabels
        categorical_mappings[column] = dict(enumerate(data[column].cat.categories))
        category_codes[column] = {c: i for i, c in categorical_mappings[column].items()}

        # replace column with codes
        data[column] = data[column].cat.codes

    # add outcome of interest to DataFrame
    data["y"] = y

    # ensures cases of interest are plotted on top
    data.sort_values("y", inplace=True)

    # smaller and more transparent markers for large ensembles, so they do not
    # overplot; up to 1000 points the seaborn defaults are kept
    n_points = data.shape[0]
    if n_points > 1000:
        factor = np.sqrt(1000 / n_points)
        size = mpl.rcParams["lines.markersize"] ** 2  # seaborn's default
        plot_kws = {
            "s": max(size * factor, 2.0),
            "alpha": max(factor, 0.05),
            "linewidth": 0,
        } | plot_kws

    # main plot body
    grid = sns.PairGrid(
        data=data, hue="y", vars=x.columns.values, diag_sharey=False, palette=palette
    )  # enables different plots in upper and lower triangles

    def _plot_triangle(which, style):
        func = grid.map_upper if which == "upper" else grid.map_lower

        # upper triangle
        match style:
            case "hexbin":

                def hexbin(x, y, *args, hue=None, **kwargs):
                    # as float, because pandas leaves out boolean columns
                    a = pd.DataFrame({"x": x, "y": y, "z": data.y.astype(float)})
                    a.plot.hexbin(
                        "x",
                        "y",
                        C="z",
                        reduce_C_function=np.mean,
                        ax=plt.gca(),
                        gridsize=10,
                        colorbar=False,
                        cmap=sns.cubehelix_palette(as_cmap=True),
                        norm=colors.Normalize(vmin=data.y.min(), vmax=data.y.max()),
                    )

                # draw contours twice to get different fill and line alphas, more interpretable
                func(hexbin, hue=None)
            case "contour":
                # draw contours twice to get different fill and line alphas, more interpretable
                func(
                    sns.kdeplot,
                    fill=True,
                    alpha=0.8,
                    bw_adjust=1.2,
                    levels=5,
                    common_norm=False,
                    cut=0,
                )  # cut = 0
                func(
                    sns.kdeplot,
                    fill=False,
                    alpha=1,
                    bw_adjust=1.2,
                    levels=5,
                    common_norm=False,
                    cut=0,
                )
            case "hist":
                func(sns.histplot)
            case "scatter":
                func(sns.scatterplot, **plot_kws)
            case None | "None" | "none":
                pass
            case _:
                raise NotImplementedError(
                    f"upper = {upper} not implemented. Use either 'scatter', 'contour', 'hist' (bivariate histogram) or None plots for upper triangle."
                )

    _plot_triangle("upper", upper)
    _plot_triangle("lower", lower)

    # diagonal
    match diag:
        case "regression":

            def my_custom_func(x, *args, hue=None, **kwargs):
                ax = plt.gca()
                sns.scatterplot(x=x, y=data.y, hue=data.y, palette=grid._orig_palette)
                sns.regplot(x=x, y=data.y, ax=ax, scatter=False)

            grid.map_diag(my_custom_func, hue=None)
        case "cdf":
            grid.map_diag(sns.ecdfplot)
        case "kde":
            grid.map_diag(sns.kdeplot, fill=False, common_norm=False, cut=0)
        case "hist":

            def histogram(x, **kwargs):
                # one bar per category for categorical uncertainties, which
                # are plotted as their codes
                sns.histplot(
                    x=x,
                    discrete=x.name in category_codes,
                    element="step",
                    common_norm=False,
                    **kwargs,
                )

            grid.map_diag(histogram)
        case _:
            raise NotImplementedError(
                f"diag = {diag} not implemented. Use either 'kde' (kernel density estimate), 'cdf' (cumulative density function), 'regression', or 'hist'."
            )

    # draw box(es)
    pad = 0.1
    cats = set(categorical_columns)
    styles = [
        (boxlims, {"colors": [box_color], "linewidths": 3, "linestyles": "solid"})
    ]
    if secondary_boxlims:
        styles.append(
            (
                secondary_boxlims,
                {"colors": ["dimgrey"], "linewidths": 2, "linestyles": "dashed"},
            )
        )

    for row, ylabel in zip(grid.axes, grid.y_vars):
        for ax, xlabel in zip(row, grid.x_vars):
            if ylabel == xlabel:
                continue
            if (
                not ax.has_data()
            ):  # keeps box from being drawn in upper triangle if empty
                ax.set_axis_off()
                continue

            xrange = ax.get_xlim()[1] - ax.get_xlim()[0]
            yrange = ax.get_ylim()[1] - ax.get_ylim()[0]

            for boxes, style in styles:
                rectangles = [
                    (x0, x1, y0, y1)
                    for box in boxes
                    for x0, x1 in _project_box(
                        box, xlabel, category_codes.get(xlabel), xrange * pad / 2
                    )
                    for y0, y1 in _project_box(
                        box, ylabel, category_codes.get(ylabel), yrange * pad / 2
                    )
                ]
                if outline == "union":
                    _draw_union_outline(ax, rectangles, zorder=100, **style)
                elif outline == "boxes":
                    for x0, x1, y0, y1 in rectangles:
                        ax.add_patch(
                            patches.Rectangle(
                                (x0, y0),
                                x1 - x0,
                                y1 - y0,
                                edgecolor=style["colors"][0],
                                facecolor="none",
                                lw=style["linewidths"],
                                ls=style["linestyles"],
                                zorder=100,
                            )
                        )
                else:
                    raise ValueError(
                        f"outline must be 'union' or 'boxes', not {outline!r}"
                    )

    # do the yticklabeling for categorical rows
    for row, ylabel in zip(grid.axes, grid.y_vars):
        if ylabel in cats:
            ax = row[0]
            labels = []
            locs = []
            mapping = categorical_mappings[ylabel]
            for i in range(-1, len(mapping) + 1):
                locs.append(i)
                try:
                    label = categorical_mappings[ylabel][i]
                except KeyError:
                    label = ""
                labels.append(label)
            ax.set_yticks(locs)
            ax.set_yticklabels(labels)

    # do the xticklabeling for categorical columns
    for ax, xlabel in zip(grid.axes[-1], grid.x_vars):
        if xlabel in cats:
            labels = []
            locs = []
            mapping = categorical_mappings[xlabel]
            for i in range(-1, len(mapping) + 1):
                locs.append(i)
                try:
                    label = categorical_mappings[xlabel][i]
                except KeyError:
                    label = ""
                labels.append(label)
            ax.set_xticks(locs)
            ax.set_xticklabels(labels, rotation=90)

    # fit subplot to data ranges, with some padding for aesthetics
    if fill_subplots:
        # for row, ylabel in zip(grid.axes, grid.y_vars):
        #     for ax, xlabel in zip(row, grid.x_vars):
        for row, ylabel in zip(grid.axes, grid.y_vars):
            for subplot, xlabel in zip(row, grid.x_vars):
                if xlabel != "":
                    upper = data[xlabel].max()
                    lower = data[xlabel].min()

                    pad_rel = (
                        upper - lower
                    ) * 0.1  # padding relative to range of data points

                    subplot.set_xlim(lower - pad_rel, upper + pad_rel)

                if ylabel != "":
                    upper = data[ylabel].max()
                    lower = data[ylabel].min()

                    pad_rel = (
                        upper - lower
                    ) * 0.1  # padding relative to range of data points

                    subplot.set_ylim(lower - pad_rel, upper + pad_rel)
    if legend:
        grid.add_legend()
        # legend markers at full size and opacity, however small and
        # transparent the markers in the plot
        legend_handles = getattr(grid.legend, "legend_handles", None)
        if legend_handles is None:  # matplotlib < 3.7
            legend_handles = grid.legend.legendHandles
        for handle in legend_handles:
            handle.set_alpha(1)
            if hasattr(handle, "set_markersize"):  # seaborn uses Line2D handles
                handle.set_markersize(mpl.rcParams["lines.markersize"])

    return grid


def _setup_figure(uncs, ax):
    """Helper function for creating the basic layout for the figures that show the box lims.

    Parameters
    ----------
    uncs : list of str
    ax : axes instance

    """
    nr_unc = len(uncs)

    # create the shaded grey background
    rect = mpl.patches.Rectangle(
        (0, -0.5), 1, nr_unc + 1.5, alpha=0.25, facecolor="#C0C0C0", edgecolor="#C0C0C0"
    )
    ax.add_patch(rect)
    ax.set_xlim(left=-0.2, right=1.2)
    ax.set_ylim(top=-0.5, bottom=max(nr_unc, 1) - 0.5)
    ax.yaxis.set_ticks(list(range(nr_unc)))
    ax.xaxis.set_ticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(uncs[::-1])


def plot_box(
    boxlim: pd.DataFrame,
    p_values: dict,
    box_init: pd.DataFrame,
    uncs: list[str],
    stats: dict,
    ax: plt.Axes,
    ticklabel_formatter: str = "{} ({})",
    boxlim_formatter: str = "{: .2g}",
    table_formatter: str = "{:.3g}",
) -> plt.Figure:
    """Helper function for parallel coordinate style visualization of a box.

    Parameters
    ----------
    boxlim : DataFrame
    p_values : dict
    box_init : DataFrame
    uncs : list
    stats: dict
    ticklabel_formatter : str
    boxlim_formatter : str
    table_formatter : str
    ax : Axes instance

    Returns
    -------
    a Figure instance


    """
    norm_box_lim = _normalize(boxlim, box_init, uncs)
    fig = plt.gcf()

    _setup_figure(uncs, ax)
    for j, u in enumerate(uncs):
        # we want to have the most restricted dimension
        # at the top of the figure
        xj = len(uncs) - j - 1

        plot_unc(box_init, xj, j, 0, norm_box_lim, boxlim, u, ax)

        # new part
        dtype = box_init[u].dtype

        props = {"facecolor": "white", "edgecolor": "white", "alpha": 0.25}
        y = xj

        # fixme don't know how to fix this ruff issue
        if dtype == object:  # noqa: E721
            elements = sorted(box_init[u][0])
            max_value = len(elements) - 1
            values = boxlim.loc[0, u]
            x = [elements.index(entry) for entry in values]
            x = [entry / max_value for entry in x]

            for xi, label in zip(x, values):
                ax.text(
                    xi,
                    y - 0.2,
                    label,
                    ha="center",
                    va="center",
                    bbox=props,
                    color="blue",
                    fontweight="normal",
                )

        else:
            props = {"facecolor": "white", "edgecolor": "white", "alpha": 0.25}

            # plot limit text labels
            x = norm_box_lim[j, 0]

            if not np.allclose(x, 0):
                label = boxlim_formatter.format(boxlim.loc[0, u])
                ax.text(
                    x,
                    y - 0.2,
                    label,
                    ha="center",
                    va="center",
                    bbox=props,
                    color="blue",
                    fontweight="normal",
                )

            x = norm_box_lim[j][1]
            if not np.allclose(x, 1):
                label = boxlim_formatter.format(boxlim.loc[1, u])
                ax.text(
                    x,
                    y - 0.2,
                    label,
                    ha="center",
                    va="center",
                    bbox=props,
                    color="blue",
                    fontweight="normal",
                )

            # plot uncertainty space text labels
            x = 0
            label = boxlim_formatter.format(box_init.loc[0, u])
            ax.text(
                x - 0.01,
                y,
                label,
                ha="right",
                va="center",
                bbox=props,
                color="black",
                fontweight="normal",
            )

            x = 1
            label = boxlim_formatter.format(box_init.loc[1, u])
            ax.text(
                x + 0.01,
                y,
                label,
                ha="left",
                va="center",
                bbox=props,
                color="black",
                fontweight="normal",
            )

        # set y labels
        qp_formatted = {}
        for key, values in p_values.items():
            values = [vi for vi in values if vi != -1]  # noqa: PLW2901

            if len(values) == 1:
                value = f"{values[0]:.2g}"
            else:
                value = "{:.2g}, {:.2g}".format(*values)
            qp_formatted[key] = value

        labels = [ticklabel_formatter.format(u, qp_formatted[u]) for u in uncs]

        labels = labels[::-1]
        ax.set_yticklabels(labels)

        # remove x tick labels
        ax.set_xticklabels([])

    cell_text = []
    for v in stats.values():
        cell_text.append([table_formatter.format(v)])

    # add table to the left
    ax.table(
        cellText=cell_text,
        colWidths=[0.1] * len(cell_text),
        rowLabels=list(stats.keys()),
        colLabels=None,
        loc="right",
        bbox=[1.2, 0.9, 0.1, 0.1],
    )
    plt.subplots_adjust(left=0.1, right=0.75)

    return fig


_PPT_STATS = ["mean", "rmse", "mass", "coverage", "density"]


def plot_ppt(peeling_trajectory, stats: list[str] | None = None):
    """Show the peeling and pasting trajectory in a figure.

    Parameters
    ----------
    peeling_trajectory : DataFrame
    stats : list of str, optional
            the statistics to plot against the left axis. By default, those of
            mean, rmse, mass, coverage, and density that are in the
            trajectory, so binary and regression PRIM both work. The number of
            restricted dimensions is always plotted against the right axis.

    Returns
    -------
    a Figure instance

    """
    if stats is None:
        stats = [s for s in _PPT_STATS if s in peeling_trajectory.columns]

    fig = plt.figure()  # a new figure, rather than drawing into the current one
    ax = host_subplot(111, figure=fig)
    ax.set_xlabel("peeling and pasting trajectory")

    par = ax.twinx()
    par.set_ylabel("nr. restricted dimensions")

    for stat in stats:
        ax.plot(peeling_trajectory[stat], label=stat)
    par.plot(peeling_trajectory["res_dim"], label="restricted dims")
    ax.grid(True, which="both")
    if peeling_trajectory[stats].to_numpy().max() <= 1:
        ax.set_ylim(bottom=0, top=1)  # shares, e.g. coverage and density
    else:
        ax.set_ylim(bottom=0)

    make_legend([*stats, "restricted_dim"], ax, ncol=len(stats) + 1, alpha=1)
    return fig


def plot_tradeoff(
    peeling_trajectory, cmap=mpl.cm.viridis, annotated=False
):  # @UndefinedVariable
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
    fig = plt.figure()
    ax = fig.add_subplot(111, aspect="equal")

    boundaries = np.arange(-0.5, max(peeling_trajectory["res_dim"]) + 1.5, step=1)
    ncolors = cmap.N
    norm = mpl.colors.BoundaryNorm(boundaries, ncolors)

    p = ax.scatter(
        peeling_trajectory["coverage"],
        peeling_trajectory["density"],
        c=peeling_trajectory["res_dim"],
        norm=norm,
        cmap=cmap,
    )
    ax.set_ylabel("density")
    ax.set_xlabel("coverage")
    ax.set_ylim(bottom=0, top=1.2)
    ax.set_xlim(left=0, right=1.2)

    if annotated:
        for _, row in peeling_trajectory.iterrows():
            ax.annotate(row["id"], (row["coverage"], row["density"]))

    ticklocs = np.arange(0, max(peeling_trajectory["res_dim"]) + 1, step=1)
    cb = fig.colorbar(p, spacing="uniform", ticks=ticklocs, drawedges=True)
    cb.set_label("nr. of restricted dimensions")

    return fig


def plot_unc(box_init, xi, i, j, norm_box_lim, box_lim, u, ax, color=None):
    """Plot a given uncertainty.

    Parameters
    ----------
    xi : int
         the row at which to plot
    i : int
        the index of the uncertainty being plotted
    j : int
        the index of the box being plotted
    u : string
        the uncertainty being plotted:
    ax : axes instance
         the ax on which to plot
    color : optional, valid mpl color

    """
    if color is None:
        color = sns.color_palette()[0]

    dtype = box_init[u].dtype

    y = xi - j * 0.1

    if dtype is object:
        elements = sorted(box_init[u][0])
        max_value = len(elements) - 1
        box_lim = box_lim[u][0]
        x = [elements.index(entry) for entry in box_lim]
        x = [entry / max_value for entry in x]
        y = [y] * len(x)

        ax.scatter(x, y, edgecolor=color, facecolor=color)

    else:
        ax.plot(norm_box_lim[i], (y, y), c=color)


def plot_boxes(x, boxes, together):
    """Helper function for plotting multiple boxlims.

    Parameters
    ----------
    x : pd.DataFrame
    boxes : list of pd.DataFrame
    together : bool

    """
    box_init = _make_box(x)
    box_lims, uncs = _get_sorted_box_lims(boxes, box_init)

    # normalize the box lims
    # we don't need to show the last box, for this is the
    # box_init, which is visualized by a grey area in this
    # plot.
    norm_box_lims = [_normalize(box_lim, box_init, uncs) for box_lim in boxes]

    if together:
        fig, ax = plt.subplots()
        _setup_figure(uncs, ax)

        for i, u in enumerate(uncs):
            colors = itertools.cycle(COLOR_LIST)
            # we want to have the most restricted dimension
            # at the top of the figure

            xi = len(uncs) - i - 1

            for j, norm_box_lim in enumerate(norm_box_lims):
                color = next(colors)
                plot_unc(box_init, xi, i, j, norm_box_lim, box_lims[j], u, ax, color)

        plt.tight_layout()
        return fig
    else:
        figs = []
        colors = itertools.cycle(COLOR_LIST)

        for j, norm_box_lim in enumerate(norm_box_lims):
            fig, ax = plt.subplots()
            _setup_figure(uncs, ax)
            ax.set_title(f"box {j}")
            color = next(colors)

            figs.append(fig)
            for i, u in enumerate(uncs):
                xi = len(uncs) - i - 1
                plot_unc(box_init, xi, i, 0, norm_box_lim, box_lims[j], u, ax, color)

            plt.tight_layout()
        return figs


class OutputFormatterMixin(abc.ABC):
    """Formatter mixin class."""

    __metaclass__ = abc.ABCMeta

    @property
    @abc.abstractmethod
    def boxes(self):
        """Property for getting a list of box limits."""

    @property
    @abc.abstractmethod
    def stats(self):
        """Property for getting a list of dicts containing the statistics for each box."""

    def boxes_to_dataframe(self):
        """Convert boxes to pandas dataframe."""
        boxes = self.boxes

        # determine the restricted dimensions
        # print only the restricted dimension
        box_lims, uncs = _get_sorted_box_lims(boxes, _make_box(self.x))
        nr_boxes = len(boxes)
        dtype = float
        index = [f"box {i + 1}" for i in range(nr_boxes)]
        for value in box_lims[0].dtypes:
            # fixme don't know how to fix this ruff issue
            if value == object:  # noqa E721
                dtype = object
                break

        columns = pd.MultiIndex.from_product([index, ["min", "max"]])
        df_boxes = pd.DataFrame(
            np.zeros((len(uncs), nr_boxes * 2)),
            index=uncs,
            dtype=dtype,
            columns=columns,
        )

        # TODO should be possible to make more efficient
        for i, box in enumerate(box_lims):
            for unc in uncs:
                values = box.loc[:, unc]
                values = values.rename({0: "min", 1: "max"})
                df_boxes.loc[unc, index[i]] = values.values
        return df_boxes

    def stats_to_dataframe(self):
        """Convert stats to pandas dataframe."""
        stats = self.stats

        index = pd.Index([f"box {i + 1}" for i in range(len(stats))])

        return pd.DataFrame(stats, index=index)

    def show_boxes(self, together=False):
        """Display boxes.

        Parameters
        ----------
        together : bool, otional

        """
        plot_boxes(self.x, self.boxes, together=together)
