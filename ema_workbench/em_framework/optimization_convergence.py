"""helper stuff for analyzing converngence of optimization results."""

import pandas as pd
from platypus import (
    Direction,
    EpsilonIndicator,
    GenerationalDistance,
    Hypervolume,
    InvertedGenerationalDistance,
    PlatypusError,
    Solution,
    Spacing,
)
from platypus import Problem as PlatypusProblem

from ..util import get_module_logger
from .optimization import Problem, rebuild_platypus_population

__all__ = [
    "EpsilonIndicatorMetric",
    "GenerationalDistanceMetric",
    "HypervolumeMetric",
    "InvertedGenerationalDistanceMetric",
    "SpacingMetric",
]

_logger = get_module_logger(__name__)


def _to_minimization(archive: pd.DataFrame, problem: Problem) -> list[Solution]:
    """Rebuild the solutions in an archive with all objectives minimized.

    Some platypus indicators ignore the direction of the objectives.

    """
    minimization_problem = PlatypusProblem(problem.nvars, problem.nobjs)
    solutions = rebuild_platypus_population(archive, problem)
    for solution in solutions:
        solution.problem = minimization_problem
        solution.objectives[:] = [
            -value if direction == Direction.MAXIMIZE else value
            for value, direction in zip(solution.objectives, problem.directions)
        ]
    return solutions


class MetricWrapper:
    """Wrapper class for wrapping platypus indicators.

    Parameters
    ----------
    reference_set : DataFrame
    problem : PlatypusProblem instance
    kwargs : dict
             any additional keyword arguments to be passed
             on to the wrapper platypus indicator class

    Notes
    -----
    this class relies on multi-inheritance and careful consideration
    of the MRO to conveniently wrap the convergence metrics provided
    by platypus.

    """

    def __init__(self, reference_set: pd.DataFrame, problem: Problem, **kwargs):
        reference_set = _to_minimization(reference_set, problem)
        try:
            # spacing,
            super().__init__(**kwargs)
        except PlatypusError:
            # hypervolume
            super().__init__(reference_set=reference_set, **kwargs)
        except TypeError:
            # rest
            super().__init__(reference_set, **kwargs)
        self.problem = problem

    def calculate(self, archive):
        solutions = _to_minimization(archive, self.problem)
        return super().calculate(solutions)


class HypervolumeMetric(MetricWrapper, Hypervolume):
    """Hypervolume metric.

    Parameters
    ----------
    reference_set : DataFrame
    problem : PlatypusProblem instance

    this is a thin wrapper around Hypervolume as provided
    by platypus to make it easier to use in conjunction with the
    workbench.

    """

    def __init__(self, reference_set: pd.DataFrame, problem: Problem, *args, **kwargs):
        if "minimum" in kwargs and "maximum" in kwargs:
            # the bounds of maximized objectives change sign and swap places
            bounds = [
                (-high, -low) if direction == Direction.MAXIMIZE else (low, high)
                for low, high, direction in zip(
                    kwargs["minimum"], kwargs["maximum"], problem.directions
                )
            ]
            kwargs["minimum"], kwargs["maximum"] = zip(*bounds)
        super().__init__(reference_set, problem, *args, **kwargs)


class GenerationalDistanceMetric(MetricWrapper, GenerationalDistance):
    """GenerationalDistance metric.

    Parameters
    ----------
    reference_set : DataFrame
    problem : PlatypusProblem instance
    d : int, default=1
        the power in the intergenerational distance function


    This is a thin wrapper around GenerationalDistance as provided
    by platypus to make it easier to use in conjunction with the
    workbench.

    see https://link.springer.com/content/pdf/10.1007/978-3-319-15892-1_8.pdf
    for more information

    """

    def __init__(self, reference_set: pd.DataFrame, problem: Problem, *args, **kwargs):
        super().__init__(reference_set, problem, *args, **kwargs)


class InvertedGenerationalDistanceMetric(MetricWrapper, InvertedGenerationalDistance):
    """InvertedGenerationalDistance metric.

    Parameters
    ----------
    reference_set : DataFrame
    problem : PlatypusProblem instance
    d : int, default=1
        the power in the inverted intergenerational distance function


    This is a thin wrapper around InvertedGenerationalDistance as provided
    by platypus to make it easier to use in conjunction with the
    workbench.

    see https://link.springer.com/content/pdf/10.1007/978-3-319-15892-1_8.pdf
    for more information

    """

    def __init__(self, reference_set: pd.DataFrame, problem: Problem, *args, **kwargs):
        super().__init__(reference_set, problem, *args, **kwargs)


class EpsilonIndicatorMetric(MetricWrapper, EpsilonIndicator):
    """EpsilonIndicator metric.

    Parameters
    ----------
    reference_set : DataFrame
    problem : PlatypusProblem instance


    this is a thin wrapper around EpsilonIndicator as provided
    by platypus to make it easier to use in conjunction with the
    workbench.

    """

    def __init__(self, reference_set: pd.DataFrame, problem: Problem, *args, **kwargs):
        super().__init__(reference_set, problem, *args, **kwargs)


class SpacingMetric(MetricWrapper, Spacing):
    """Spacing metric.

    Parameters
    ----------
    problem : PlatypusProblem instance


    this is a thin wrapper around Spacing as provided
    by platypus to make it easier to use in conjunction with the
    workbench.

    """

    def __init__(self, reference_set: pd.DataFrame, problem: Problem, *args, **kwargs):
        super().__init__(reference_set, problem, *args, **kwargs)
