"""A collection of classes for interfacing with simulation models.

Any model that is to be controlled from the workbench is controlled via
an instance of an extension of this abstract base class.

"""

import copy
import math
import operator
import os
from collections import defaultdict
from collections.abc import Callable

import numpy as np

from ..util import EMAError
from ..util.ema_logging import get_module_logger, method_logger
from .outcomes import Outcome
from .parameters import (
    CategoricalParameter,
    Constant,
    ParameterMapDescriptor,
    Variable,
)
from .points import ExperimentReplication, Sample
from .util import NamedObject, NamedObjectMapDescriptor, combine

# Created on 23 dec. 2010
#
# .. codeauthor:: jhkwakkel <j.h.kwakkel (at) tudelft (dot) nl>
#

__all__ = [
    "AbstractModel",
    "FileModel",
    "Model",
    "Replicator",
    "ReplicatorModel",
    "SingleReplication",
]
_logger = get_module_logger(__name__)


class AbstractModel(NamedObject):
    """Abstract base class for models.

    This is an abstract base class
    and cannot be used directly.

    Attributes
    ----------
    uncertainties : list
                    list of parameter instances
    levers : list
             list of parameter instances
    outcomes : list
               list of outcome instances
    name : str
           alphanumerical name of model structure interface
    output : dict
             this should be a dict with the names of the outcomes as
             key

    When extending this class :meth:`model_init` and
    :meth:`run_model` have to be implemented.

    """

    @property
    def outcomes_output(self) -> dict:
        """Getter for outcomes output."""
        return self._outcomes_output

    @outcomes_output.setter
    def outcomes_output(self, outputs):
        """Setter for outcomes output."""
        for outcome in self.outcomes:
            data = [outputs[var] for var in outcome.variable_name]
            value = outcome.process(data)

            # the time index of a time series can be an output of the model
            time_variable = getattr(outcome, "time_variable", None)
            if time_variable is not None:
                value = outcome.attach_time(value, outputs[time_variable])

            self._outcomes_output[outcome.name] = value

    @property
    def output_variables(self) -> list[str]:
        """Getter for output variables."""
        if self._output_variables is None:
            self._output_variables = [
                var for o in self.outcomes for var in o.variable_name
            ]
            # the outputs of the model that contain the time index of a
            # time series outcome
            for outcome in self.outcomes:
                time_variable = getattr(outcome, "time_variable", None)
                if (
                    time_variable is not None
                    and time_variable not in self._output_variables
                ):
                    self._output_variables.append(time_variable)

        return self._output_variables

    uncertainties = ParameterMapDescriptor()
    levers = ParameterMapDescriptor()
    outcomes = NamedObjectMapDescriptor(Outcome)
    constants = NamedObjectMapDescriptor(Constant)

    def __init__(self, name: str):
        """Interface to the model.

        Parameters
        ----------
        name : str
               name of the model. The name should be a valid python identifier

        Raises
        ------
        EMAError if name is not a valid python identifier

        """
        if not name.isidentifier():
            raise EMAError(
                f"'{name}' is not a valid Python identifier. Starting from version 3.0 of the EMAworkbench,"
                " the name of model must be valid python identifiers"
            )

        super().__init__(name)

        self._output_variables = None
        self._outcomes_output = {}
        self._constraints_output = {}
        self.policy = None
        self._initialized_policy = None

    @method_logger(__name__)
    def model_init(self, policy: Sample):
        """Initialize the model.

        Parameters
        ----------
        policy : dict
                 policy to be run.

        """
        self.policy = policy

        remove = []
        for key, value in policy.items():
            if hasattr(self, key):
                setattr(self, key, value)
                remove.append(key)

        for k in remove:
            del policy[k]

    @method_logger(__name__)
    def _transform(self, sampled_parameters: Sample, parameters: list[Variable]):
        """Transform the sampled parameters."""
        if not parameters:
            # no parameters defined, so nothing to transform, mainly
            # useful for manual specification of scenario /  policy
            # without having to define uncertainties / levers
            return

        temp = {}
        for par in parameters:
            # only keep uncertainties that exist in this model
            try:
                value = sampled_parameters[par.name]
            except KeyError:
                if par.default is not None:
                    value = par.default
                else:
                    _logger.debug(
                        f"parameter {par.name} not found in sampled_parameters"
                    )
                    continue

            multivalue = False
            if isinstance(par, CategoricalParameter) and par.multivalue:
                multivalue = True
                values = value

            # translate uncertainty name to variable name
            for i, varname in enumerate(par.variable_name):
                # a bit hacky implementation, investigate some kind of
                # zipping of variable_names and values
                if multivalue:
                    value = values[i]

                temp[varname] = value

        sampled_parameters.data = temp

    @method_logger(__name__)
    def run_model(self, scenario: Sample, policy: Sample, constants: Sample) -> None:
        """Run the model for the specified scenario, policy, and constants.

        Parameters
        ----------
        scenario : Sample instance
        policy : Sample instance
        constants : Sample instance

        """
        if not self.initialized(policy):
            # model_init and _transform change the policy, so keep a copy
            initialized_policy = copy.deepcopy(policy)
            self._initialized_policy = None  # in case model_init fails
            self.model_init(policy)
            self._initialized_policy = initialized_policy

        self._transform(scenario, self.uncertainties)
        self._transform(policy, self.levers)
        self._transform(constants, self.constants)

    def _validate_parameter_names(self) -> None:
        """Check that the names of uncertainties, levers, and constants are unique.

        The values of uncertainties, levers, and constants are combined into
        a single set of keyword arguments for the model, and into a single
        row of experiments. So, a name may be used only once across all three,
        and, for a model with replications, not as a key of a replication.
        A shaped parameter is also stored as one column for each element, named
        ``<name>_<index>``, so these names may not be used either.

        This is checked once before running, rather than when parameters are
        added, so the order in which uncertainties, levers, and constants are
        specified does not matter.

        Raises
        ------
        EMAError
            if a name is used more than once

        """
        owners = defaultdict(list)
        for kind, parameters in (
            ("uncertainty", self.uncertainties),
            ("lever", self.levers),
            ("constant", self.constants),
        ):
            for parameter in parameters:
                description = f"{kind} '{parameter.name}'"
                names = {parameter.name}
                shape = getattr(parameter, "shape", None)
                if shape is not None:
                    names.update(
                        f"{parameter.name}_{i}" for i in range(math.prod(shape))
                    )
                for name in names:
                    owners[name].append(description)

        # the keys of the replications of a Replicator are passed to the model
        # as well. The keys can differ between replications, so use all of them
        replications = getattr(self, "_replications", None) or []
        for key in sorted({key for replication in replications for key in replication}):
            owners[key].append(f"replication key '{key}'")

        clashes = {name: users for name, users in owners.items() if len(users) > 1}
        if clashes:
            details = "; ".join(
                f"'{name}' is used by {' and '.join(users)}"
                for name, users in sorted(clashes.items())
            )
            raise EMAError(
                f"the names of uncertainties, levers, and constants of model "
                f"'{self.name}' must be unique: {details}"
            )

    @method_logger(__name__)
    def initialized(self, policy: Sample) -> bool:
        """Check if model has been initialized with this policy.

        A policy with the same name can have other values in a later call to
        perform_experiments, so both the name and the values are compared.

        Parameters
        ----------
        policy : a Sample instance

        """
        current = self._initialized_policy
        return (
            current is not None
            and current.name == policy.name
            and current.keys() == policy.keys()
            and all(np.array_equal(current[key], policy[key]) for key in policy)
        )

    @method_logger(__name__)
    def reset_model(self):
        """Reset the model.

        The default implementation only sets the outputs to an empty dict.

        """
        self._outcomes_output = {}
        self._constraints_output = {}

    @method_logger(__name__)
    def cleanup(self):
        """Perform any cleanup after all experiments have completed.

        This model is called after finishing all the experiments, but
        just prior to returning the results. This method gives a hook for
        doing any cleanup, such as closing applications.

        In case of running in parallel, this method is called during
        the cleanup of the pool, just prior to removing the temporary
        directories.

        """

    def as_dict(self):
        """Return a dict representation of the model."""

        def join_attr(field):
            joined = ", ".join(
                [
                    repr(entry)
                    for entry in sorted(field, key=operator.attrgetter("name"))
                ]
            )
            return f"[{joined}]"

        model_spec = {}

        klass = self.__class__.__name__
        name = self.name

        uncs = ""
        for uncertainty in self.uncertainties:
            uncs += "\n" + repr(uncertainty)

        model_spec["class"] = klass
        model_spec["name"] = name
        model_spec["uncertainties"] = join_attr(self.uncertainties)
        model_spec["outcomes"] = join_attr(self.outcomes)
        model_spec["constants"] = join_attr(self.constants)

        return model_spec


class MyDict(dict):
    """Hacky helper class."""

    # bit of a dirty hack to be able to assign attributes to a dict
    # in a replication context


class Replicator(AbstractModel):
    """Base class for a model where experiments are run for multiple replications."""

    @property
    def replications(self):
        """Getter for replications."""
        return self._replications

    @replications.setter
    def replications(self, replications: int | list[dict]):
        """Setter for replications."""
        # int
        if isinstance(replications, int):
            # TODO:: use a repeating generator instead

            self._replications = [MyDict() for _ in range(replications)]
            self.nreplications = replications
        elif isinstance(replications, list):
            # should we check if all are dict?
            # TODO:: this needs testing
            self._replications = [MyDict(**entry) for entry in replications]
            self.nreplications = len(replications)
        else:
            raise TypeError(
                f"Replications should be int or list, not {type(replications)}"
            )

    @method_logger(__name__)
    def run_model(self, scenario: Sample, policy: Sample, constants: Sample) -> None:
        """Run the model for the specified scenario, policy, and constants.

        Parameters
        ----------
        scenario : Sample instance
        policy : Sample instance
        constants : Sample instance

        """
        super().run_model(scenario, policy, constants)

        constants = {c.name: c.value for c in self.constants}
        outputs = defaultdict(list)
        partial_experiment = combine(scenario, self.policy, constants)

        for i, rep in enumerate(self.replications):
            _logger.debug(f"replication {i} of {self.nreplications}")
            rep.id = i
            experiment = ExperimentReplication(scenario, self.policy, constants, rep)
            output = self.run_experiment(experiment)
            for key, value in output.items():
                outputs[key].append(value)

        self.outcomes_output = outputs

        # perhaps set constraints with the outcomes instead
        # this avoids double processing, it also means that
        # each constraint needs to apply to an actual outcome
        self.constraints_output = (partial_experiment, self.outcomes_output)


class SingleReplication(AbstractModel):
    """Base class for models that require only a single replication."""

    @method_logger(__name__)
    def run_model(self, scenario: Sample, policy: Sample, constants: Sample) -> None:
        """Run the model for the specified scenario, policy, and constants.

        Parameters
        ----------
        scenario : Sample instance
        policy : Sample instance
        constants : Sample instance

        """
        super().run_model(scenario, policy, constants)
        experiment = ExperimentReplication(scenario, self.policy, constants)

        outputs = self.run_experiment(experiment)

        self.outcomes_output = outputs
        self.constraints_output = (experiment, self.outcomes_output)


class BaseModel(AbstractModel):
    """Generic class for working with models implemented as a Python callable.

    Parameters
    ----------
    name : str
    function : callable
               a function with each of the uncertain parameters as a
               keyword argument

    Attributes
    ----------
    uncertainties : listlike
                    list of parameter
    levers : listlike
             list of parameter instances
    outcomes : listlike
               list of outcome instances
    name : str
           alphanumerical name of model structure interface
    output : dict
             this should be a dict with the names of the outcomes as key

    """

    def __init__(self, name: str, function: Callable | None = None):
        """Init."""
        super().__init__(name)

        if not callable(function):
            raise ValueError("Function should be callable")

        self.function = function

    @method_logger(__name__)
    def run_experiment(self, experiment: ExperimentReplication):
        """Run the model for the specified single replication of an experiment.

        Parameters
        ----------
        experiment : dict like

        """
        model_output = self.function(**experiment)

        # TODO: might it be possible to somehow abstract this
        # perhaps expose a get_data on modelInterface?
        # different connectors can than implement only this
        # get method
        results = {}
        for i, variable in enumerate(self.output_variables):
            try:
                value = model_output[variable]
            except KeyError:
                _logger.warning(f"variable {variable} not found in model output")
                value = None
            except TypeError:
                value = model_output[i]
            results[variable] = value
        return results

    def as_dict(self) -> dict:
        """Return a dict representation of the model."""
        model_specs = super().as_dict()
        model_specs["function"] = self.function
        return model_specs


class WorkingDirectoryModel(AbstractModel):
    """Base class for a model that needs its dedicated working directory."""

    @property
    def working_directory(self) -> str:
        """Getter for working directory."""
        return self._working_directory

    @working_directory.setter
    def working_directory(self, path: str):
        """Setter for working directory."""
        wd = os.path.abspath(path)
        _logger.debug(f"setting working directory to {wd}")
        self._working_directory = wd

    def __init__(self, name: str, wd: str | None = None):
        """Interface to the model.

        Parameters
        ----------
        name : str
               name of the modelInterface. The name should contain only
               alpha-numerical characters.
        working_directory : str
                            working_directory for the model.

        Raises
        ------
        EMAError
            if name contains non alpha-numerical characters
        ValueError
            if working_directory does not exist
        """
        super().__init__(name)
        self.working_directory = wd

        if not os.path.exists(self.working_directory):
            raise ValueError(
                f"Working directory {self.working_directory} does not exist"
            )

    def as_dict(self) -> dict:
        """Return a dict representation of the model."""
        model_specs = super().as_dict()
        model_specs["working_directory"] = self.working_directory
        return model_specs


class FileModel(WorkingDirectoryModel):
    """Base class for a model that uses underlying files."""

    @property
    def working_directory(self) -> str:
        """Getter for working directory."""
        return self._working_directory

    @working_directory.setter
    def working_directory(self, path: str):
        """Setter for working directory."""
        wd = os.path.abspath(path)
        _logger.debug(f"setting working directory to {wd}")
        self._working_directory = wd

    def __init__(self, name, wd: str | None = None, model_file: str | None = None):
        """Interface to the model.

        Parameters
        ----------
        name : str
               name of the modelInterface. The name should contain only
               alpha-numerical characters.
        working_directory : str
                            working_directory for the model.
        model_file  : str
                     the name of the model file

        Raises
        ------
        EMAError
            if name contains non alpha-numerical characters
        ValueError
            if model_file cannot be found
            if the current working directory is the same as the working
            directory of the model


        The parallelization code offered by the workbench implicitly assumes
        that the current working directory (i.e., os.getwcd()) is different
        from the directory in which the model resides.

        It is best practice to place the model files in a subdirectory of
        the folder within which the file resides used for performing
        experiments.

        """
        super().__init__(name, wd=wd)

        path_to_file = os.path.join(self.working_directory, model_file)
        if not os.path.isfile(path_to_file):
            raise ValueError(
                f"Cannot find model file: {model_file},\nPath to file: {path_to_file}"
            )

        if os.getcwd() == self.working_directory:
            raise ValueError(
                f"The working directory of the model cannot be the same as the current working directory\nBoth are: {self.working_directory}"
            )

        self.model_file = model_file

    def as_dict(self) -> dict:
        """Return a dict representation of the model."""
        model_specs = super().as_dict()
        model_specs["model_file"] = self.model_file
        return model_specs


class Model(SingleReplication, BaseModel):
    """Default model class for python callables that are run once per experiment."""


class ReplicatorModel(Replicator, BaseModel):
    """Default model class for python callables that are run for multiple replications per experiment."""
