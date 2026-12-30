"""Check the compiled kernel against exhaustive search. Needs NumPy only."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np


def load():
    """Import qqa._native without qqa itself, which would need PyTorch."""
    for folder in map(Path, sys.path):
        for path in (folder / "qqa").glob("_native*"):
            if path.suffix in (".so", ".pyd"):
                spec = importlib.util.spec_from_file_location("_native", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
    raise SystemExit("The installed wheel has no compiled kernel.")


def main() -> int:
    native = load()
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 12):
        for cooling in (False, True):
            q = np.triu(rng.integers(-9, 10, (n, n)), 1).astype(float)
            q += q.T
            linear = rng.integers(-9, 10, n).astype(float)
            points = np.array(list(itertools.product((0, 1), repeat=n)), dtype=float)
            energies = points @ linear + 0.5 * np.einsum("ij,ij->i", points @ q, points)
            row, index = np.nonzero(q)
            start = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(np.bincount(row, minlength=n), out=start[1:])
            x = np.zeros(n, dtype=np.uint8)
            arguments = (n, len(index), start, index.astype(np.int32), q[row, index], linear, x)
            found, steps = native.qubo(*arguments, 0.05, 1, cooling)
            value = x @ linear + 0.5 * x @ q @ x
            assert steps > 0 and abs(found - value) < 1e-9
            assert cooling or found == energies.min(), (n, found, energies.min())
    print("native kernel ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
