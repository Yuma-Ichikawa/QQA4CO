"""Anytime parallel search for QUBO: annealing starts, tabu refinement and recombination.

QQA on an accelerator produces many diverse, good assignments at once. A CPU core changes one
variable at a time and pays only for its neighbours, which makes it the better finisher. This
module runs both together for a fixed wall-clock budget:

* every CPU thread cools one random start, then alternates tabu search with recombination of
  two elite solutions;
* optionally, one thread keeps annealing a QQA population and queues its best members.

The compiled kernel ``qqa._native`` is used when the installed wheel contains it. Without it the
same schedule runs on an incremental NumPy tabu search.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import torch

from qqa.compile import SparseQUBO

try:
    from qqa import _native  # type: ignore[attr-defined]
except ImportError:
    _native = None

Improvement = Callable[[float, np.ndarray, str], None]


def native_available() -> bool:
    """Whether the installed wheel contains the compiled kernel."""
    return _native is not None


@dataclass(frozen=True, slots=True)
class QUBOSearchResult:
    """Best assignment found within the budget."""

    solution: torch.Tensor
    objective: float
    runtime: float
    seconds_to_best: float
    native: bool
    accelerated: bool
    history: tuple[tuple[float, float, str], ...] = field(default=())
    """``(seconds, objective, source)`` of every improvement."""


class _Symmetric:
    """Compressed adjacency of ``c @ x + sum(w_uv x_u x_v)`` with both edge directions."""

    def __init__(self, qubo: SparseQUBO):
        n = qubo.num_variables
        self.n, self.constant = n, qubo.constant
        self.linear = qubo.linear.detach().cpu().numpy().astype(np.float64)
        source, target = qubo.edge_index.cpu().numpy()
        weight = qubo.edge_weight.detach().cpu().numpy().astype(np.float64)
        row = np.concatenate((source, target))
        order = np.argsort(row, kind="stable")
        self.index = np.concatenate((target, source))[order].astype(np.int32)
        self.value = np.concatenate((weight, weight))[order]
        self.start = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(row, minlength=n), out=self.start[1:])
        field_sum = np.bincount(row, weights=np.concatenate((weight, weight)), minlength=n)
        # In a pure cut problem an assignment and its complement describe the same cut.
        self.symmetric = bool(weight.size) and np.allclose(2 * self.linear, -field_sum)

    def gains(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Energy change of every flip, and the energy without the constant."""
        row = np.repeat(np.arange(self.n), np.diff(self.start))
        pairs = np.bincount(row, weights=self.value * x[self.index], minlength=self.n)
        energy = float(self.linear @ x + 0.5 * (pairs @ x))
        return np.where(x == 1, -1.0, 1.0) * (self.linear + pairs), energy

    def energy(self, x: np.ndarray) -> float:
        return self.gains(x)[1]


def _python_slice(q: _Symmetric, x: np.ndarray, seconds: float, rng: np.random.Generator) -> float:
    """Tabu search with neighbour-local updates. Improves ``x`` in place."""
    deadline = perf_counter() + seconds
    gain, energy = q.gains(x)
    best, best_energy = x.copy(), energy
    until = np.zeros(q.n, dtype=np.int64)
    tenure = max(5, min(q.n // 100 + 7, 40))
    step = idle = 0
    while step % 32 or perf_counter() < deadline:
        step += 1
        blocked = np.where(until > step, math.inf, gain)
        i = int(blocked.argmin())
        j = int(gain.argmin())
        if energy + gain[j] < best_energy - 1e-9:
            i = j
        if until[i] > step and i != j:
            continue
        sign = -1.0 if x[i] else 1.0
        energy += gain[i]
        gain[i] = -gain[i]
        x[i] ^= 1
        span = slice(q.start[i], q.start[i + 1])
        near = q.index[span]
        gain[near] += sign * np.where(x[near] == 1, -q.value[span], q.value[span])
        until[i] = step + tenure + int(rng.integers(10))
        if energy < best_energy - 1e-9:
            best_energy, idle = energy, 0
            best[:] = x
        else:
            idle += 1
            if idle > max(2000, 10 * q.n):
                x[:] = best
                x[rng.integers(0, q.n, max(4, q.n // 20))] ^= 1
                gain, energy = q.gains(x)
                until[:] = 0
                idle = 0
    x[:] = best
    return q.energy(x)


class _Elite:
    def __init__(self, report: Improvement, size: int = 16):
        self.lock = threading.Lock()
        self.size, self.report = size, report
        self.points: list[tuple[float, bytes]] = []
        self.best = math.inf

    def add(self, energy: float, x: np.ndarray, source: str) -> None:
        key = x.tobytes()
        with self.lock:
            if any(key == known for _, known in self.points):
                return
            self.points = sorted([*self.points, (energy, key)], key=lambda p: p[0])[: self.size]
            if energy < self.best - 1e-9:
                self.best = energy
                self.report(energy, x.copy(), source)

    def parents(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
        with self.lock:
            points = self.points
        if len(points) < 2:
            return None
        a, b = sorted(rng.choice(len(points), 2, replace=False))
        return tuple(np.frombuffer(points[i][1], np.uint8) for i in (a, b))  # type: ignore[return-value]


def as_sparse_qubo(problem: Any) -> SparseQUBO:
    """Accept a :class:`SparseQUBO`, a QUBO problem, or a square matrix ``Q`` of ``x' Q x``."""
    if isinstance(problem, SparseQUBO):
        return problem
    sparse = getattr(problem, "sparse_qubo", None)
    if isinstance(sparse, SparseQUBO):
        return sparse
    generate = getattr(problem, "generate_qubo_matrix", None)
    matrix = generate() if callable(generate) else problem
    return SparseQUBO.from_dense(torch.as_tensor(matrix, dtype=torch.float64))


def search_qubo(
    problem: Any,
    *,
    budget: float = 10.0,
    threads: int | None = None,
    seed: int = 0,
    device: str | torch.device = "auto",
    accelerate: bool | None = None,
    starts: Iterable[Any] = (),
    on_improvement: Improvement | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> QUBOSearchResult:
    """Minimize a QUBO for ``budget`` seconds and return the best assignment.

    Parameters
    ----------
    problem:
        A :class:`~qqa.compile.SparseQUBO`, a QUBO problem such as ``qqa.MaxCut``, or a square
        matrix ``Q`` that defines ``x' Q x``.
    threads:
        CPU search threads. ``None`` uses up to eight cores with the native kernel and one
        thread otherwise, because the NumPy search holds the interpreter lock.
    device, accelerate:
        ``accelerate=None`` adds QQA populations when they help: always without the native
        kernel, and otherwise on CUDA for dense models with 1,000 variables or more. The native
        search is ahead on sparse models and on Apple GPUs, which share memory bandwidth with
        the CPU. ``True`` forces QQA on ``device`` and ``False`` disables it.
    starts:
        Known assignments to refine first.
    on_improvement:
        Called as ``(objective, assignment, source)`` for each new best solution.
    should_stop:
        Polled between time slices to end the search early.
    """
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("budget must be a positive number of seconds.")
    if threads is not None and (isinstance(threads, bool) or threads < 1):
        raise ValueError("threads must be a positive integer or None.")
    qubo = as_sparse_qubo(problem)
    q = _Symmetric(qubo)
    n = q.n
    began = perf_counter()
    deadline = began + budget
    if threads is None:
        threads = min(8, os.cpu_count() or 1) if _native is not None else 1
    halt = threading.Event()
    history: list[tuple[float, float, str]] = []

    def report(energy: float, x: np.ndarray, source: str) -> None:
        value = energy + q.constant
        history.append((perf_counter() - began, value, source))
        if on_improvement is not None:
            on_improvement(value, x, source)

    elite = _Elite(report)
    queue: list[np.ndarray] = []
    queue_lock = threading.Lock()
    for start in starts:
        point = np.asarray(torch.as_tensor(start).detach().cpu()).reshape(-1)
        if point.size != n:
            raise ValueError(f"every start must have {n} variables.")
        point = (point > 0.5).astype(np.uint8)
        elite.add(q.energy(point), point, "start")
        queue.append(point)

    def stopped() -> bool:
        if should_stop is not None and should_stop():
            halt.set()
        return halt.is_set() or perf_counter() >= deadline - 0.002

    def slice_search(x: np.ndarray, seconds: float, cooling: bool, rng) -> float:
        seconds = min(seconds, deadline - perf_counter())
        if seconds <= 0.002:
            return q.energy(x)
        if _native is None:
            return _python_slice(q, x, seconds, rng)
        arguments = (n, q.value.size, q.start, q.index, q.value, q.linear, x)
        return _native.qubo(*arguments, seconds, int(rng.integers(2**63)), cooling)[0]

    failures: list[BaseException] = []

    def worker(ident: int) -> None:
        rng = np.random.default_rng((seed, ident))
        # Cooling needs time in proportion to the size. Slices keep the threads in contact.
        cooling = min(0.1 + n / 5000, 0.3 * budget)
        refine = min(0.15 + n / 20_000, 1.0)
        first = True
        while first or not stopped():
            with queue_lock:
                given = queue.pop() if queue else None
            parents = None if given is not None else elite.parents(rng)
            if given is not None:
                x, source = given.copy(), "refined-start"
            elif first or parents is None or rng.random() < 0.15:
                x, source = rng.integers(0, 2, n, dtype=np.uint8), "tabu"
                length = min(cooling, 0.3 * max(0.05, deadline - perf_counter()))
                elite.add(slice_search(x, length, True, rng), x, "annealing")
                if not first:
                    cooling *= 1.3  # slower cooling reaches better valleys
            else:
                a, b = parents
                if q.symmetric and 2 * np.count_nonzero(a == b) < n:
                    b = 1 - b
                mixed = np.where(rng.random(n) < rng.uniform(0.3, 0.7), a, b)
                x, source = mixed.astype(np.uint8), "recombination"
                x[rng.random(n) < rng.uniform(0, 0.02)] ^= 1
            first = False
            elite.add(slice_search(x, refine, False, rng), x, source)

    def accelerator() -> None:
        from qqa.annealing import anneal
        from qqa.problems.qubo import SparseQUBOProblem
        from qqa.utils import resolve_device

        place = resolve_device(device)
        target = SparseQUBOProblem(qubo, place)
        epochs = 400
        while not stopped():
            started = perf_counter()
            found = anneal(
                target,
                sol_size=max(16, min(256, 40_000_000 // n)),
                num_epochs=epochs,
                device=place,
                verbose=False,
                record_history=False,
                polish=False,
                return_population=True,
                time_limit=max(0.05, deadline - perf_counter()),
            )
            if found.final_population is None:
                raise RuntimeError("QQA returned no population.")
            population = (found.final_population.reshape(-1, n) > 0.5).cpu()
            energies = qubo.to("cpu").energy(population.to(qubo.linear.dtype))
            order = torch.argsort(energies)[: 2 * threads].tolist()
            with queue_lock:
                queue[:] = [population[i].numpy().astype(np.uint8) for i in reversed(order)]
            if perf_counter() - started < 1.0:
                epochs = min(20_000, epochs * 2)

    def guarded(target, *arguments) -> None:
        try:
            target(*arguments)
        except BaseException as exc:  # noqa: BLE001 - reported on the calling thread
            failures.append(exc)
            halt.set()

    if accelerate is None:
        dense = n >= 1000 and qubo.density > 0.2
        accelerate = budget > 3 and (_native is None or (dense and torch.cuda.is_available()))
    pool = [threading.Thread(target=guarded, args=(worker, i), daemon=True) for i in range(threads)]
    if accelerate:
        pool.append(threading.Thread(target=guarded, args=(accelerator,), daemon=True))
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    if failures:
        raise failures[0]
    energy, key = elite.points[0]
    solution = torch.from_numpy(np.frombuffer(key, np.uint8).copy())
    return QUBOSearchResult(
        solution=solution,
        objective=energy + q.constant,
        runtime=perf_counter() - began,
        seconds_to_best=history[-1][0],
        native=_native is not None,
        accelerated=bool(accelerate),
        history=tuple(history),
    )
