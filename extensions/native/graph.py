"""Python FFI for optional offline graph preprocessing."""

import ctypes
from pathlib import Path
import numpy as np


def pool(times, institutions, devices, pressures):
    ints = [
        np.ascontiguousarray(a, dtype=np.int64) for a in [times, institutions, devices]
    ]
    values = np.ascontiguousarray(pressures, dtype=np.float64)
    if any(a.ndim != 1 or len(a) != len(values) for a in ints) or values.ndim != 1:
        raise ValueError("expected equal-length one-dimensional arrays")
    lib = ctypes.CDLL(str(Path(__file__).with_name("libgraph.so")))
    ip = np.ctypeslib.ndpointer(np.int64, ndim=1, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    out = np.empty(2 * len(values), dtype=np.float64)
    lib.sentinel_pool.argtypes = [ctypes.c_size_t, ip, ip, ip, fp, fp]
    if lib.sentinel_pool(len(values), *ints, values, out):
        raise ValueError("invalid chronological input")
    return out.reshape(-1, 2)


if __name__ == "__main__":
    got = pool([1, 2, 2, 3, 1900], [1] * 5, [1, 1, 2, 2, 1], [1, 0.5, 0.25, 0, 0])
    np.testing.assert_allclose(got, [[0, 0], [1, 1], [0, 1], [0.25, 1.75 / 3], [0, 0]])
    print("Native graph pooling matches expected causal windows.")
