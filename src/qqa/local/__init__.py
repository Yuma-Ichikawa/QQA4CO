"""Structure-aware repair and local refinement plugins."""

from qqa.local.advanced import (
    QUBOLocalSearchResult,
    iterated_local_search,
    k_flip_search,
    path_relink,
    tabu_search,
)
from qqa.local.archive import EliteArchive, EliteEntry, HistoricalEliteCallback
from qqa.local.search import QUBOSearchResult, native_available, search_qubo
from qqa.local.sparse_qubo import LocalSearchResult, sparse_qubo_descent
from qqa.local.structured import (
    StructuredSearchResult,
    kempe_coloring_search,
    maxcut_fm_search,
    mis_swap_search,
    three_opt_tour,
    two_opt_tour,
    walksat_search,
)

__all__ = [
    "EliteArchive",
    "EliteEntry",
    "HistoricalEliteCallback",
    "LocalSearchResult",
    "QUBOLocalSearchResult",
    "QUBOSearchResult",
    "StructuredSearchResult",
    "iterated_local_search",
    "k_flip_search",
    "kempe_coloring_search",
    "maxcut_fm_search",
    "mis_swap_search",
    "native_available",
    "path_relink",
    "search_qubo",
    "sparse_qubo_descent",
    "tabu_search",
    "three_opt_tour",
    "two_opt_tour",
    "walksat_search",
]
