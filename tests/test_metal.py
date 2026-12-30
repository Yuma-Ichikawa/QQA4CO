"""The default device of an Apple silicon Mac is Metal, which has no double precision."""

from __future__ import annotations

import networkx as nx
import pytest
import torch

import qqa
from qqa.utils import wide_dtype

metal = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an Apple silicon GPU"
)


def test_wide_dtype():
    assert wide_dtype("cpu") is torch.float64
    assert wide_dtype("cuda:0") is torch.float64
    assert wide_dtype(torch.device("mps")) is torch.float32


@metal
@pytest.mark.parametrize(
    "build",
    [
        lambda g: qqa.MaxCut(g),
        lambda g: qqa.MaximumIndependentSet(g),
        lambda g: qqa.Coloring(g, 4),
        lambda g: qqa.SherringtonKirkpatrick(N=30, seed=0, device="mps"),
        lambda g: qqa.Knapsack(N=20, seed=0, device="mps"),
    ],
    ids=["maxcut", "mis", "coloring", "spin", "knapsack"],
)
def test_solve_runs_on_metal(build):
    problem = build(nx.random_regular_graph(3, 40, seed=0))
    result = qqa.solve(problem, profile="fast", budget=2, device="mps")
    assert result.objective_value is not None and result.feasible


def test_auto_device_follows_the_tensors_of_the_problem(monkeypatch):
    from qqa import api

    monkeypatch.setattr(
        api, "resolve_device", lambda device: "cuda" if device == "auto" else device
    )
    spin = qqa.SherringtonKirkpatrick(N=12, seed=0)
    assert api._device_for(spin, "auto") == "cpu"
    assert api._device_for(spin, "cuda") == "cuda"
    assert api._device_for(qqa.MaxCut(nx.path_graph(4)), "auto") == "cuda"
    monkeypatch.undo()
    for problem in (spin, qqa.Knapsack(N=12, seed=0)):
        assert qqa.solve(problem, profile="fast", budget=1).objective_value is not None
