"""em_framework namespace."""

__all__ = [
    "ArrayOutcome",
    "AutoAdaptiveOutputSpaceExplorationAlgorithm",
    "BooleanParameter",
    "CategoricalParameter",
    "Category",
    "Constant",
    "Constraint",
    "EpsilonIndicatorMetric",
    "ExperimentReplication",
    "FASTSampler",
    "FileModel",
    "FullFactorialSampler",
    "GenerationalDistanceMetric",
    "HypervolumeMetric",
    "IntegerParameter",
    "InvertedGenerationalDistanceMetric",
    "IpyparallelEvaluator",
    "LHSSampler",
    "MPIEvaluator",
    "Model",
    "MonteCarloSampler",
    "MorrisSampler",
    "MultiprocessingEvaluator",
    "OutputSpaceExplorationAlgorithm",
    "Problem",
    "RealParameter",
    "ReplicatorModel",
    "Sample",
    "Samplers",
    "ScalarOutcome",
    "SequentialEvaluator",
    "SobolSampler",
    "SpacingMetric",
    "TimeSeriesOutcome",
    "acceptable",
    "epsilon_nondominated",
    "failures",
    "get_SALib_problem",
    "load_archives",
    "model",
    "optimize",
    "outcomes",
    "parameters",
    "parameters_from_csv",
    "parameters_to_csv",
    "perform_experiments",
    "rebuild_platypus_population",
    "regret",
    "robustness_scores",
    "samplers",
    "satisficing",
]

from .evaluators import (
    Samplers,
    SequentialEvaluator,
    optimize,
    perform_experiments,
)
from .model import FileModel, Model, ReplicatorModel
from .optimization import (
    Problem,
    epsilon_nondominated,
    load_archives,
    rebuild_platypus_population,
)
from .optimization_convergence import (
    EpsilonIndicatorMetric,
    GenerationalDistanceMetric,
    HypervolumeMetric,
    InvertedGenerationalDistanceMetric,
    SpacingMetric,
)
from .outcomes import ArrayOutcome, Constraint, ScalarOutcome, TimeSeriesOutcome
from .parameters import (
    BooleanParameter,
    CategoricalParameter,
    Category,
    Constant,
    IntegerParameter,
    RealParameter,
    parameters_from_csv,
    parameters_to_csv,
)
from .points import ExperimentReplication, Sample
from .robustness import (
    acceptable,
    failures,
    regret,
    robustness_scores,
    satisficing,
)
from .salib_samplers import FASTSampler, MorrisSampler, SobolSampler, get_SALib_problem
from .samplers import (
    FullFactorialSampler,
    LHSSampler,
    MonteCarloSampler,
)

try:
    from .futures_ipyparallel import IpyparallelEvaluator
except ImportError:
    # no warning at import, which every worker process would repeat when
    # running experiments in parallel. Instead, using it raises an ImportError.
    class IpyparallelEvaluator:
        """Placeholder for the IpyparallelEvaluator, ipyparallel is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "IpyparallelEvaluator requires ipyparallel, install it with "
                "pip install ema_workbench[parallel]"
            )


from .futures_mpi import MPIEvaluator
from .futures_multiprocessing import MultiprocessingEvaluator
from .outputspace_exploration import (
    AutoAdaptiveOutputSpaceExplorationAlgorithm,
    OutputSpaceExplorationAlgorithm,
)
