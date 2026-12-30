# Search a QUBO for a fixed time

`qqa.search_qubo` returns the best assignment it can find within a wall-clock budget. Use it for
Max-Cut, Ising and other unconstrained binary quadratic models when the answer matters more than
the behaviour of a single algorithm. `qqa.solve` remains the pure QQA route.

```python
import networkx as nx
import qqa

graph = nx.gnm_random_graph(2000, 20000, seed=1)
result = qqa.search_qubo(qqa.MaxCut(graph), budget=10)

print(-result.objective)        # cut size
print(result.seconds_to_best)
print(result.solution)          # tensor of zeros and ones
```

The first argument can also be a `qqa.compile.SparseQUBO` or a square matrix `Q` of `x' Q x`.
Smaller objectives are better.

## What runs

- Each CPU thread cools a random start, refines it with tabu search and then recombines pairs of
  elite solutions.
- QQA populations run beside it when they help: always in the pure Python build, and on CUDA for
  dense models with 1,000 variables or more. Choose with `accelerate=True` or `False`.

The search does not prove optimality. Small models can continue with
`qqa.solve(..., goal="prove")`.

## Watch, start and stop

```python
result = qqa.search_qubo(
    problem,
    budget=60,
    starts=[known_solution],
    on_improvement=lambda value, x, source: print(value, source),
    should_stop=lambda: cancelled,
)
```

## Compiled and pure Python builds

`pip install qqa` picks a wheel with the compiled kernel on Linux, macOS and Windows. Other
platforms get the pure Python wheel and a slower search. `qqa.local.native_available()` tells
which one is installed. To compile from a checkout, set `QQA_BUILD_NATIVE=1` before installing.

## Measured

Max-Cut on the [G-set](https://web.stanford.edu/~yyye/yyye/Gset/), 10 seconds, one run each, on an
Apple M2 with 8 cores. The best known cuts come from the literature.

| Graph | Vertices | Best known | `qqa.solve` 0.11.0, CPU | `search_qubo`, compiled | `search_qubo`, pure Python |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 800 | 11,624 | 11,459 | **11,624** after 0.3 s | 11,621 |
| G22 | 2,000 | 13,359 | 12,960 | **13,359** after 1.3 s | 13,174 |
| G43 | 1,000 | 6,660 | — | **6,660** after 0.3 s | — |
| G55 | 5,000 | 10,299 | 9,238 | 10,289 | 9,742 |
| G70 | 10,000 | 9,595 | 5,322 | 9,568 | 8,740 |

`qqa.solve` uses its balanced profile here. More replicas, a longer schedule or a CUDA device
improve it.
