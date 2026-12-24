"""Type aliases used throughout the workbench."""

from collections.abc import Sequence

import numpy as np

__all__ = ["NumpySeedLike", "RNGLike", "StdlibSeedLike"]

type NumpySeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
type RNGLike = np.random.Generator | np.random.BitGenerator
type StdlibSeedLike = int | float | str | bytes | bytearray
