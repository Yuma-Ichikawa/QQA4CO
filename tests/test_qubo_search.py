"""Parallel QUBO search: exact on small models, consistent, bounded and interruptible."""

from __future__ import annotations

import itertools
from time import perf_counter

import networkx as nx
import numpy as np
import pytest
import torch

import qqa
from qqa.compile import SparseQUBO
from qqa.local import search as module
from qqa.local import search_qubo, tabu_search


def random_qubo(n: int, seed: int, density: float = 1.0) -> SparseQUBO:
    rng = np.random.default_rng(seed)
    matrix = np.triu(rng.integers(-9, 10, (n, n)) * (rng.random((n, n)) < density))
    return SparseQUBO.from_dense(torch.tensor(matrix, dtype=torch.float64), constant=2.5)


def optimum(qubo: SparseQUBO) -> float:
    points = torch.tensor(
        list(itertools.product((0.0, 1.0), repeat=qubo.num_variables)), dtype=torch.float64
    )
    return float(qubo.energy(points).min())


@pytest.fixture(params=["native", "python"])
def kernel(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(module, "_native", None)
    elif not module.native_available():
        pytest.skip("this build has no compiled kernel")
    return request.param


def test_finds_the_optimum_of_small_models(kernel):
    for seed in range(5):
        qubo = random_qubo(11, seed, density=0.6)
        result = search_qubo(qubo, budget=0.25, threads=2, seed=seed)
        assert result.objective == pytest.approx(optimum(qubo))
        value = float(qubo.energy(result.solution.to(torch.float64)))
        assert value == pytest.approx(result.objective)
        assert result.native == (kernel == "native") and not result.accelerated


def test_history_callback_and_starts(kernel):
    graph = nx.random_regular_graph(4, 60, seed=1)
    problem = qqa.MaxCut(graph)
    seen = []
    known = torch.zeros(60)
    result = search_qubo(
        problem, budget=0.4, starts=[known], on_improvement=lambda *event: seen.append(event)
    )
    assert seen[0][0] == 0.0 and seen[0][2] == "start"
    values = [value for value, *_ in seen]
    assert values == sorted(values, reverse=True) and values[-1] == result.objective
    assert result.seconds_to_best <= result.runtime < 1.5
    assert problem.score_summary(result.solution)["value"] == -result.objective


def test_stops_on_request(kernel):
    started = perf_counter()
    search_qubo(random_qubo(40, 1), budget=30, should_stop=lambda: perf_counter() - started > 0.3)
    assert perf_counter() - started < 5


def test_errors_reach_the_caller():
    def broken(*_):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        search_qubo(random_qubo(8, 0), budget=0.2, on_improvement=broken)
    for bad in ({"budget": 0}, {"budget": float("nan")}, {"threads": 0}):
        with pytest.raises(ValueError):
            search_qubo(random_qubo(8, 0), **bad)
    with pytest.raises(ValueError, match="variables"):
        search_qubo(random_qubo(8, 0), budget=0.1, starts=[torch.zeros(3)])


def test_accepts_matrices_and_empty_models():
    matrix = torch.tensor([[-1.0, 2.0], [0.0, -1.5]])
    assert search_qubo(matrix, budget=0.1).objective == pytest.approx(-1.5)
    lonely = SparseQUBO(torch.tensor([1.0, -2.0]), torch.empty((2, 0)), torch.empty(0))
    assert search_qubo(lonely, budget=0.1).solution.tolist() == [0, 1]


def test_qqa_population_feeds_the_search():
    qubo = random_qubo(80, 3)
    result = search_qubo(qubo, budget=1.5, threads=1, accelerate=True, device="cpu")
    assert result.accelerated
    assert result.objective <= search_qubo(qubo, budget=0.5, threads=1).objective + 1e-9


def test_dense_and_sparse_problem_kernels_agree():
    qubo = random_qubo(20, 5)
    dense = qqa.SparseQUBOProblem(qubo)
    sparse = qqa.SparseQUBOProblem(qubo, dense_threshold=1.0)
    x = torch.rand((7, 20), dtype=torch.float64)
    torch.testing.assert_close(dense.loss_fn(x), sparse.loss_fn(x))
    torch.testing.assert_close(dense.loss_fn(x), qubo.energy(x))


def test_tabu_search_keeps_exact_local_updates():
    qubo = random_qubo(30, 9, density=0.3)
    start = torch.zeros(30, dtype=torch.float64)
    result = tabu_search(qubo, start, iterations=300)
    assert result.objective == pytest.approx(float(qubo.energy(result.solution)))
    assert result.objective <= float(qubo.energy(start))
