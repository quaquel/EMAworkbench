"""Support for running experiments on any concurrent.futures executor."""

from __future__ import annotations

import hashlib
import multiprocessing.util
import os
import pickle
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed

from ..util import get_module_logger
from .evaluators import BaseEvaluator
from .experiment_runner import ExperimentRunner
from .futures_util import setup_working_directories
from .model import AbstractModel
from .points import Experiment

try:
    # also handles models that are defined in a script or notebook, which the
    # workers of e.g. loky and Dask can't import. Both depend on cloudpickle.
    from cloudpickle import dumps
except ImportError:
    from pickle import dumps

__all__ = ["ExecutorEvaluator"]

_logger = get_module_logger(__name__)


class _Worker(threading.local):
    """The models loaded by a worker, which is either a process or a thread."""

    key = None
    runner = None
    cleanup = None

    def get_runner(self, key: str, models: bytes, root_dir: str | None):
        """Return the experiment runner, and load the models if they are new."""
        # a runner cleans up and drops its models if an experiment fails
        if self.key != key or self.runner.msis is None:
            if self.cleanup is not None:
                self.cleanup()

            models = pickle.loads(models)  # noqa: S301
            if root_dir is not None:
                # threads share a process id, so each worker needs its own root
                worker_dir = tempfile.mkdtemp(dir=root_dir)
                setup_working_directories(models, worker_dir)

            self.runner = ExperimentRunner(models)
            self.key = key
            # unlike atexit, this also runs at the end of a forked process
            self.cleanup = multiprocessing.util.Finalize(
                None, _cleanup, args=(self.runner,), exitpriority=10
            )
        return self.runner


_worker = _Worker()


def _cleanup(runner: ExperimentRunner) -> None:
    """Clean up the models of a runner, unless this has already been done."""
    if runner.msis is not None:
        runner.cleanup()


def _run_experiment(
    key: str, models: bytes, root_dir: str | None, experiment: Experiment
) -> dict:
    """Run a single experiment in a worker."""
    return _worker.get_runner(key, models, root_dir).run_experiment(experiment)


class ExecutorEvaluator(BaseEvaluator):
    """Evaluator for experiments using any concurrent.futures executor.

    This evaluator is experimental and can change without a deprecation period.

    Parameters
    ----------
    msis : collection of models
    executor : Executor instance, optional
               The executor to run the experiments on. It is not shut down by
               the evaluator. By default, the evaluator starts and shuts down
               its own ProcessPoolExecutor.
    n_workers : int, optional
                The number of processes of the default executor. Can't be
                combined with executor.

    Notes
    -----
    The models are pickled, and each worker loads its own copy. If cloudpickle
    is installed, models can also be defined in a notebook. Models with a
    working directory run in a copy of that directory, which is made in the
    current working directory. So, if workers are on other machines, this has
    to be on a shared file system.

    Log messages of the workers are not forwarded to the main process.

    """

    def __init__(
        self,
        msis: AbstractModel | list[AbstractModel],
        executor: Executor | None = None,
        n_workers: int | None = None,
    ):
        """Init."""
        super().__init__(msis)
        if executor is not None and n_workers is not None:
            raise ValueError("n_workers can't be combined with your own executor")

        self.n_workers = n_workers
        self.root_dir = None
        self._executor = executor
        self._owns_executor = executor is None

    def initialize(self):
        """Start the default executor, and create a directory if it is needed."""
        if any(hasattr(model, "working_directory") for model in self._msis):
            self.root_dir = tempfile.mkdtemp(prefix="tmp", dir=os.getcwd())
        if self._owns_executor:
            self._executor = ProcessPoolExecutor(self.n_workers)

    def finalize(self):
        """Shut down the default executor, and remove the directory."""
        if self._owns_executor:
            self._executor.shutdown(cancel_futures=True)
        if self.root_dir is not None:
            # the workers of another executor can still have files open
            shutil.rmtree(self.root_dir, ignore_errors=True)
            self.root_dir = None

    def evaluate_experiments(
        self, experiments: Iterable[Experiment], callback: Callable, **kwargs
    ):
        """Evaluate experiments."""
        # Not every executor has an initializer, so the models are part of each
        # task. A worker only loads them if they differ from what it has.
        models = dumps(list(self._msis))
        key = hashlib.sha256(models + str(self.root_dir).encode()).hexdigest()

        futures = {}
        try:
            for experiment in experiments:
                future = self._executor.submit(
                    _run_experiment, key, models, self.root_dir, experiment
                )
                futures[future] = experiment
            _logger.info(f"submitted {len(futures)} experiments")

            for future in as_completed(futures):
                callback(futures.pop(future), future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
