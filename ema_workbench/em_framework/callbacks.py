"""Abstract base class for a callback and a default implementation.

If you want to store the data in a way that is different from the
functionality provided by the default callback, you can write your own
extension of callback. For example, you can easily implement a callback
that stores the data in e.g. a NoSQL file.

The only method to implement is the __call__ magic method. To use logging of
progress, always call super.

"""

from __future__ import annotations

import abc
import csv
import math
import os
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from ..util import ema_exceptions, get_module_logger
from .outcomes import Outcome
from .parameters import (
    BooleanParameter,
    CategoricalParameter,
    IntegerParameter,
    Parameter,
)
from .points import Experiment, flatten_sample
from .util import ProgressTrackingMixIn

if TYPE_CHECKING:
    from typing import Any

#
# Created on 22 Jan 2013
#
# .. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>
#

__all__ = ["AbstractCallback", "DefaultCallback", "FileBasedCallback"]
_logger = get_module_logger(__name__)


class AbstractCallback(ProgressTrackingMixIn, metaclass=abc.ABCMeta):
    """Abstract base class from which different call back classes can be derived.

    Callback is responsible for storing the results of the runs.

    Parameters
    ----------
    uncertainties : list
                    list of uncertain parameters
    levers : list
             list of lever parameters
    outcomes : list
               a list of outcomes
    nr_experiments : int
                     the total number of experiments to be executed
    reporting_interval : int, optional
                         the interval between progress logs
    reporting_frequency: int, optional
                         the total number of progress logs
    log_progress : bool, optional
                   if true, progress is logged, if false, use
                   tqdm progress bar.


    Attributes
    ----------
    i : int
        a counter that keeps track of how many experiments have been
        saved
    nr_experiments: int
    outcomes : list
    parameters : list
                 combined list of uncertain parameters and lever parameters
    reporting_interval : int,
                         the interval between progress logs

    """

    def __init__(
        self,
        uncertainties: list[Parameter],
        levers: list[Parameter],
        outcomes: list[Outcome],
        nr_experiments: int,
        reporting_interval: int | None = None,
        reporting_frequency: int = 10,
        log_progress: bool = False,
    ):
        """Init."""
        super().__init__(nr_experiments, reporting_frequency, _logger, log_progress)

        self.i = 0
        self.nr_experiments = nr_experiments
        self.outcomes = outcomes
        # the names of the outcomes of models with replications, which is set
        # by perform_experiments. Used for outcomes with declared dimensions.
        self.replicated_outcomes = set()
        self.parameters = [*uncertainties, *levers]

        if reporting_interval is None:
            reporting_interval = max(1, round(nr_experiments / reporting_frequency))

        self.reporting_interval = reporting_interval

    @abc.abstractmethod
    def __call__(self, experiment: Experiment, outcomes: dict[str, Any]) -> None:
        """Method responsible for storing results.

        The implementation in this class only keeps track of how many runs
        have been completed and logging this. Any extension of
        AbstractCallback needs to implement this method. If one want
        to use the logging provided here, call it via super.

        Parameters
        ----------
        experiment: Experiment instance
        outcomes: dict
                  the outcomes dict

        """
        super().__call__(1)

    @abc.abstractmethod
    def get_results(self) -> Any:
        """Method for retrieving the results.

        Called after all experiments have been completed. Any extension of AbstractCallback needs to
        implement this method.
        """


class DefaultCallback(AbstractCallback):
    """Default callback class.

    Parameters
    ----------
    uncertainties : list
                    list of uncertain parameters
    levers : list
             list of lever parameters
    outcomes : list
               a list of outcomes
    nr_experiments : int
                     the total number of experiments to be executed
    reporting_interval : int, optional
                         the interval between progress logs
    reporting_frequency: int, optional
                         the total number of progress logs
    log_progress : bool, optional
                   if true, progress is logged, if false, use
                   tqdm progress bar.


    Callback can be used in perform_experiments as a means for
    specifying the way in which the results should be handled. If no
    callback is specified, this default implementation is used. This
    one can be overwritten or replaced with a callback of your own
    design. For example if you prefer to store the result in a database
    or write them to a text file.
    """

    def __init__(
        self,
        uncertainties: list[Parameter],
        levers: list[Parameter],
        outcomes: list[Outcome],
        nr_experiments: int,
        reporting_interval: int = 100,
        reporting_frequency: int = 10,
        log_progress: bool = False,
    ):
        """Init.

        Parameters
        ----------
        uncertainties : list
                        list of uncertain parameters
        levers : list
                 list of lever parameters
        outcomes : list
                   a list of outcomes
        nr_experiments : int
                         the total number of experiments to be executed
        reporting_interval : int, optional
                             the interval between progress logs
        reporting_frequency: int, optional
                             the total number of progress logs
        log_progress : bool, optional
                       if true, progress is logged, if false, use
                       tqdm progress bar.

        """
        super().__init__(
            uncertainties,
            levers,
            outcomes,
            nr_experiments,
            reporting_interval,
            reporting_frequency,
            log_progress,
        )
        self.cases = np.empty(
            (nr_experiments, len(uncertainties) + len(levers)), dtype=object
        )
        self.uncertainty_and_lever_labels = [
            (entry.name, "") for entry in self.parameters
        ]
        self.uncertainties = [u.name for u in uncertainties]
        self.levers = [l.name for l in levers]  # noqa: E741
        self.results = {}

        dtypes = []
        for parameter in self.parameters:
            dtype = "float"
            if isinstance(parameter, BooleanParameter):
                dtype = "bool"
            elif isinstance(parameter, CategoricalParameter):
                dtype = "object"
            elif isinstance(parameter, IntegerParameter):
                dtype = "int"

            if parameter.shape is None:
                dtypes.append((parameter.name, dtype))
            else:
                for i in range(math.prod(parameter.shape)):
                    name = f"{parameter.name}_{i}"
                    dtypes.append((name, dtype))

        dtypes.extend(
            [
                ("scenario", "object"),
                ("policy", "object"),
                ("model", "object"),
            ]
        )
        self.dtypes = dtypes
        self.cases = np.empty(nr_experiments, dtype=dtypes)

        # coordinates returned by the model, e.g., the time index of a time
        # series, by outcome name. These have to be the same for all experiments
        self._coords = {}
        # outcomes with declared dimensions for which the shape has been checked
        self._checked_outcomes = set()

        for outcome in self.outcomes:
            shape = outcome.shape
            if shape is not None:
                shape = (nr_experiments, *shape)
                self.results[outcome.name] = self._setup_outcomes_array(
                    shape, dtype=outcome.dtype
                )

    def _store_case(self, experiment):
        """Helper method for storing cases."""
        scenario = experiment.scenario
        policy = experiment.policy
        index = experiment.experiment_id

        combined = scenario | policy

        # user specified samples can lack a value for some of the parameters
        for parameter in self.parameters:
            if parameter.name not in combined:
                combined[parameter.name] = self._get_missing_value(parameter)

        # self.cases[index] = (
        #     tuple([scenario[u] for u in self.uncertainties])
        #     + tuple([policy[l] for l in self.levers])
        #     + (scenario.name, policy.name, experiment.model_name)
        # )
        self.cases[index] = (
            *flatten_sample(combined, self.parameters),
            scenario.name,
            policy.name,
            experiment.model_name,
        )

    def _get_missing_value(self, parameter):
        """Helper method for the value to store if a sample has no value for a parameter.

        This mirrors what is used when running the model: the default of the
        parameter if there is one. Otherwise, the model falls back on its own
        default, which is unknown here, so we store nan. This is only possible
        for real valued parameters.

        """
        value = parameter.default
        if value is None:
            if isinstance(parameter, IntegerParameter):
                raise ema_exceptions.EMAError(
                    f"no value for parameter {parameter.name} in sample, and the "
                    "parameter has no default"
                )
            value = np.nan

        if parameter.shape is not None:
            value = np.full(parameter.shape, value)
        return value

    def _store_outcomes(self, case_id, outcomes):
        """Helper method for storing outcomes."""
        for outcome in self.outcomes:
            outcome_name = outcome.name

            try:
                outcome_res = outcomes[outcome_name]
            except KeyError:
                message = f"outcome {outcome_name} not specified as outcome in model(s)"
                _logger.debug(message)
            else:
                declared = getattr(outcome, "dims", None) is not None
                replicated = outcome_name in self.replicated_outcomes

                if isinstance(outcome_res, xr.DataArray):
                    if declared:
                        outcome.check_labels(outcome_res, replicated=replicated)
                        self._store_coords(outcome_name, outcome_res)
                    outcome_res = outcome_res.values

                if declared and outcome_name not in self._checked_outcomes:
                    # check once, with the first result, so a problem is
                    # reported before all experiments have been run
                    outcome.check_shape(
                        np.shape(outcome_res),
                        replicated=replicated,
                        coords=self._coords.get(outcome_name),
                    )
                    self._checked_outcomes.add(outcome_name)

                if declared and outcome_name in self.results:
                    # numpy would repeat the values of a result with another shape
                    expected = self.results[outcome_name].shape[1:]
                    if np.shape(outcome_res) != expected:
                        raise ema_exceptions.EMAError(
                            f"the results of outcome '{outcome_name}' should have the "
                            f"same shape for all experiments and models, but the shape "
                            f"is {np.shape(outcome_res)} instead of {expected}"
                        )

                data = np.asarray(outcome_res)
                try:
                    if outcome.shape is None:
                        self._promote_dtype(outcome_name, data.dtype)
                    self.results[outcome_name][case_id,] = outcome_res
                except KeyError:
                    # the first result for this outcome, which can have any
                    # number of dimensions
                    shape = list(data.shape)
                    shape.insert(0, self.nr_experiments)

                    self.results[outcome_name] = self._setup_outcomes_array(
                        shape, data.dtype
                    )
                    self.results[outcome_name][case_id,] = outcome_res

    def _store_coords(self, outcome_name: str, outcome_res: xr.DataArray) -> None:
        """Helper method for storing the coordinates returned by the model.

        The coordinates, e.g., the time index of a time series, are stored for
        the first experiment. For all other experiments, they have to be the
        same.
        """
        stored = self._coords.setdefault(outcome_name, {})
        for dim in outcome_res.dims:
            if dim not in outcome_res.coords:
                continue
            values = outcome_res.coords[dim].values
            if dim not in stored:
                stored[dim] = values
            elif not np.array_equal(stored[dim], values):
                raise ema_exceptions.EMAError(
                    f"the {dim} index of outcome '{outcome_name}' differs between "
                    f"experiments. All experiments need to have the same {dim} index."
                )

    def _promote_dtype(self, name: str, dtype: np.dtype) -> None:
        """Change the dtype of the results if needed, e.g., for a float after an integer."""
        results = self.results[name]
        kinds = {results.dtype.kind, dtype.kind}
        if kinds <= set("biufc") or kinds == {"U"}:
            promoted = np.promote_types(results.dtype, dtype)
            if promoted != results.dtype:
                self.results[name] = results.astype(promoted)

    def __call__(self, experiment: Experiment, outcomes: dict[str, Any]) -> None:
        """Method responsible for storing results.

        This method calls :meth:`super` first, thus utilizing the logging provided there.

        Parameters
        ----------
        experiment: Experiment instance
        outcomes: dict
                the outcomes dict

        """
        super().__call__(experiment, outcomes)
        self._store_case(experiment)
        self._store_outcomes(experiment.experiment_id, outcomes)

    def get_results(
        self,
    ) -> tuple[pd.DataFrame, dict[str, np.ndarray | xr.DataArray]]:
        """Return the experiments and their results.

        The results of an outcome with declared dimensions, e.g., a
        TimeSeriesOutcome with a time index, are returned as a DataArray. All
        other results are returned as numpy arrays.
        """
        outcomes_by_name = {outcome.name: outcome for outcome in self.outcomes}

        results = {}
        for k, v in self.results.items():
            if not np.ma.is_masked(v):
                results[k] = v.data
            else:
                _logger.warning(
                    "some experiments have failed, returning masked result arrays"
                )
                results[k] = v

            outcome = outcomes_by_name[k]
            if getattr(outcome, "dims", None) is not None:
                # for a DataArray, the results of failed experiments are nan
                results[k] = outcome.label_results(
                    results[k],
                    replicated=k in self.replicated_outcomes,
                    coords=self._coords.get(k),
                )

        cases = pd.DataFrame.from_records(self.cases)

        # we want to ensure the dtypes for the columns in the experiments dataframe match
        # the type of uncertainty. The exception is needed in case their are missing values (i.e. nans).
        # nans can only ever be a float.
        for name, dtype in self.dtypes:
            try:
                if dtype == "object":
                    dtype = "category"  # noqa: PLW2901
                cases[name] = cases[name].astype(dtype)
            except Exception:  # noqa S110
                pass

        return cases, results

    def _setup_outcomes_array(self, shape, dtype):
        """Helper method for setting up the datastructure for the outcomes."""
        array = np.ma.empty(shape, dtype=dtype)
        array.mask = True
        return array


class FileBasedCallback(AbstractCallback):
    """Callback that stores data in csv files while running th model.

    Parameters
    ----------
    uncertainties : list
                    list of uncertain parameters
    levers : list
             list of lever parameters
    outcomes : list
               a list of outcomes
    nr_experiments : int
                     the total number of experiments to be executed
    reporting_interval : int, optional
                         the interval between progress logs
    reporting_frequency: int, optional
                         the total number of progress logs
    log_progress : bool, optional
                   if true, progress is logged, if false, use
                   tqdm progress bar.

    Warnings
    --------
    This class is still in beta.
    the data is stored in ./temp, relative to the current
    working directory. If this directory already exists, it will be
    overwritten.

    """

    def __init__(
        self,
        uncertainties: list[Parameter],
        levers: list[Parameter],
        outcomes: list[Outcome],
        nr_experiments: int,
        reporting_interval: int = 100,
        reporting_frequency: int = 10,
    ):
        """Init."""
        super().__init__(
            uncertainties,
            levers,
            outcomes,
            nr_experiments,
            reporting_interval=reporting_interval,
            reporting_frequency=reporting_frequency,
        )

        self.directory = os.path.abspath("./temp")
        if os.path.exists(self.directory):
            shutil.rmtree(self.directory)
        os.makedirs(self.directory)

        self.experiments_fh = open(  # noqa: SIM115
            os.path.join(self.directory, "experiments.csv"), "w"
        )

        # write experiments.csv header row
        header = [p.name for p in self.parameters] + ["scenario_id", "policy", "model"]
        writer = csv.writer(self.experiments_fh)
        writer.writerow(header)

        self.outcome_fhs = {}
        for outcome in self.outcomes:
            name = outcome.name
            self.outcome_fhs[name] = open(  # noqa: SIM115
                os.path.join(self.directory, f"{name}.csv"), "w"
            )

    def _store_case(self, experiment):
        """Helper method for storing a single experiment."""
        scenario = experiment.scenario
        policy = experiment.policy

        case = []
        for parameter in self.parameters:
            name = parameter.name
            try:
                value = scenario[name]
            except KeyError:
                try:
                    value = policy[name]
                except KeyError:
                    value = np.nan
            finally:
                case.append(value)

        case.append(scenario.name)
        case.append(policy.name)
        case.append(experiment.model_name)

        writer = csv.writer(self.experiments_fh)
        writer.writerow(case)

    def _store_outcomes(self, outcomes):
        """Helper method for storing outcomes."""
        for outcome in self.outcomes:
            name = outcome.name
            data = outcomes[name]

            try:
                data = [str(entry) for entry in data]
            except TypeError:
                data = [str(data)]

            fh = self.outcome_fhs[name]
            writer = csv.writer(fh)
            writer.writerow(data)

    def __call__(self, experiment, outcomes):
        """Method responsible for storing results.

        This method calls :meth:`super` first, thus utilizing the logging provided there.

        Parameters
        ----------
        experiment: Experiment instance
        outcomes: dict
                the outcomes dict

        """
        super().__call__(experiment, outcomes)

        # store the case
        self._store_case(experiment)

        # store outcomes
        self._store_outcomes(outcomes)

    def get_results(self):
        """Return the experiments and their results."""
        # TODO:: metadata

        self.experiments_fh.close()
        for value in self.outcome_fhs.values():
            value.close()

        return self.directory
