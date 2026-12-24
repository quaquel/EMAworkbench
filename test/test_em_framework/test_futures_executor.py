"""Tests for the evaluator that uses a concurrent.futures executor."""

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest

from ema_workbench import (
    Constant,
    EMAError,
    Model,
    RealParameter,
    ScalarOutcome,
    perform_experiments,
)
from ema_workbench.em_framework.futures_executor import ExecutorEvaluator
from ema_workbench.em_framework.model import FileModel, SingleReplication

SAMPLING = {
    "uncertainty_sampling_kwargs": {"rng": 42},
    "lever_sampling_kwargs": {"rng": 42},
}


def add(x=0.0, lever=0.0, constant=0.0):
    """Simple model."""
    return {"y": x + 10 * lever + constant}


def fail(x=0.0, lever=0.0):
    """Model that fails for part of the input space."""
    if x > 0.5:
        raise KeyError("model failed")
    return {"y": x}


def die(x=0.0, lever=0.0):
    """Model that ends its process, like a crash in a DLL."""
    os._exit(1)


def make_model(function):
    """Return a model with an uncertainty, a lever, and an outcome."""
    model = Model("model", function=function)
    model.uncertainties = [RealParameter("x", 0, 1)]
    model.levers = [RealParameter("lever", 0, 1)]
    model.outcomes = [ScalarOutcome("y", kind=ScalarOutcome.MAXIMIZE)]
    return model


class DirectoryModel(SingleReplication, FileModel):
    """Model that reads and writes in its working directory."""

    def run_experiment(self, experiment):
        """Add the value in the model file to x."""
        directory = Path(self.working_directory)
        (directory / "output.txt").write_text(str(experiment["x"]))
        value = float((directory / self.model_file).read_text())
        return {"y": float((directory / "output.txt").read_text()) + value}


@pytest.fixture(scope="module", params=[ProcessPoolExecutor, ThreadPoolExecutor])
def executor(request):
    """Return an executor that is shared by the tests."""
    with request.param(2) as executor:
        yield executor


def test_same_results_as_sequential(executor):
    model = make_model(add)
    expected_experiments, expected = perform_experiments(model, 20, 3, **SAMPLING)

    with ExecutorEvaluator(model, executor=executor) as evaluator:
        experiments, outcomes = evaluator.perform_experiments(20, 3, **SAMPLING)

    columns = ["x", "lever"]
    assert experiments[columns].equals(expected_experiments[columns])
    np.testing.assert_array_equal(outcomes["y"], expected["y"])


def test_model_error_is_raised(executor):
    """The error is raised, and the workers can still be used afterwards."""
    with (
        ExecutorEvaluator(make_model(fail), executor=executor) as evaluator,
        pytest.raises(EMAError, match="model failed"),
    ):
        evaluator.perform_experiments(20, **SAMPLING)

    with ExecutorEvaluator(make_model(add), executor=executor) as evaluator:
        _, outcomes = evaluator.perform_experiments(20, **SAMPLING)
    assert len(outcomes["y"]) == 20


def test_changed_model(executor):
    """A change to the model within the context is used by the workers."""
    model = make_model(add)
    with ExecutorEvaluator(model, executor=executor) as evaluator:
        _, before = evaluator.perform_experiments(10, **SAMPLING)
        model.constants = [Constant("constant", 100)]
        _, after = evaluator.perform_experiments(10, **SAMPLING)

    np.testing.assert_allclose(after["y"], before["y"] + 100)


def test_working_directory(executor, tmp_path, monkeypatch):
    """Each worker has its own copy of the working directory."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.txt").write_text("5")
    monkeypatch.chdir(tmp_path)

    model = DirectoryModel("model", wd=str(source), model_file="model.txt")
    model.uncertainties = [RealParameter("x", 0, 1)]
    model.outcomes = [ScalarOutcome("y")]
    with ExecutorEvaluator(model, executor=executor) as evaluator:
        experiments, outcomes = evaluator.perform_experiments(20)

    np.testing.assert_allclose(outcomes["y"], experiments["x"] + 5)
    assert [path.name for path in source.iterdir()] == ["model.txt"]
    assert [path.name for path in tmp_path.iterdir()] == ["source"]


def test_optimize(executor, tmp_path):
    model = make_model(add)
    with ExecutorEvaluator(model, executor=executor) as evaluator:
        results, _ = evaluator.optimize(
            nfe=40,
            population_size=20,
            epsilons=[0.1],
            filename="archive.tar.gz",
            directory=str(tmp_path),
        )
    assert len(results) > 0


def test_default_executor_reports_dead_worker():
    """A worker that dies raises an error, and does not hang."""
    with (
        ExecutorEvaluator(make_model(die), n_workers=1) as evaluator,
        pytest.raises(BrokenProcessPool),
    ):
        evaluator.perform_experiments(4)


def test_executor_and_n_workers():
    with (
        ThreadPoolExecutor(1) as executor,
        pytest.raises(ValueError, match="n_workers"),
    ):
        ExecutorEvaluator(make_model(add), executor=executor, n_workers=2)
