"""Shared NumPy array types for the FP64 solvers and their results."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Int8Array = NDArray[np.int8]
Int32Array = NDArray[np.int32]
IndexArray = NDArray[np.intp]
