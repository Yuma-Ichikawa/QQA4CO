// Native local search for sparse and dense QUBO: tabu search and simulated annealing.
//
// The kernel takes plain buffers, runs without the GIL and returns after a time slice, so that
// several Python threads can search with different seeds and exchange solutions in between.
// It is optional. qqa.local.search falls back to an incremental NumPy search without it.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
// A large finite sentinel, because the kernel is compiled with finite-math assumptions.
constexpr double kInf = 1e300;
inline bool finite(double v) { return v < 1e299 && v > -1e299; }

struct Random {
    std::uint64_t s[2];
    explicit Random(std::uint64_t seed) {
        for (auto& v : s) {
            seed += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            v = z ^ (z >> 31);
        }
    }
    std::uint64_t next() {  // xoroshiro128+
        const std::uint64_t a = s[0];
        std::uint64_t b = s[1];
        const std::uint64_t out = a + b;
        b ^= a;
        s[0] = ((a << 24) | (a >> 40)) ^ b ^ (b << 16);
        s[1] = (b << 37) | (b >> 27);
        return out;
    }
    int below(int n) { return static_cast<int>(((next() >> 32) * static_cast<std::uint64_t>(n)) >> 32); }
    double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

struct Deadline {
    Clock::time_point end;
    explicit Deadline(double seconds)
        : end(Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                 std::chrono::duration<double>(seconds))) {}
    bool passed() const { return Clock::now() >= end; }
};

// Minimize sum c_i x_i + sum_{i<j} q_ij x_i x_j over x in {0,1}^n. The matrix holds both
// (i, j) and (j, i). Iterated one-flip tabu search.
//
// Each step needs the smallest gain among the free variables. Variables are grouped in blocks
// with cached minima. A flip touches the blocks of its neighbours only, which makes a step on a
// sparse graph far cheaper than a scan of all variables.
class Tabu {
  public:
    Tabu(int n, const std::int64_t* start, const std::int32_t* index, const double* value,
         const double* linear, unsigned char* x, std::uint64_t seed)
        : n(n), start(start), index(index), value(value), linear(linear), x(x), rng(seed),
          gain(n), key(n), fixed(n, 0), blocks((n + size - 1) / size), low(blocks), any(blocks),
          dirty(blocks, 0), ring(ringSize) {}

    double run(double seconds, std::int64_t& steps) {
        const Deadline deadline(seconds);
        std::vector<unsigned char> best(x, x + n);
        restart();
        double record = energy, local = energy;
        const int tenure = std::max(5, std::min(n / 100 + 7, 40));
        const std::int64_t patience = std::max<std::int64_t>(10000, 12LL * n);
        std::int64_t idle = 0;
        int strength = std::max(4, n / 40);
        while ((step & 63) != 0 || !deadline.passed()) {
            ++step;
            release();
            clean();
            double free = kInf, all = kInf;
            const double *l = low.data(), *a = any.data();
            for (int b = 0; b < blocks; ++b) free = l[b] < free ? l[b] : free;
            for (int b = 0; b < blocks; ++b) all = a[b] < all ? a[b] : all;
            // Aspiration: a forbidden flip is welcome if it beats the record.
            const bool aspire = all < free && energy + all < record - 1e-9;
            if (!aspire && free >= kInf) continue;
            const int chosen = aspire ? select(any, gain, all) : select(low, key, free);
            flip(chosen);
            hold(chosen, tenure + rng.below(10));
            if (energy < local - 1e-9) {
                local = energy;
                idle = 0;
                if (energy < record - 1e-9) {
                    record = energy;
                    std::copy(x, x + n, best.begin());
                }
            } else if (++idle > patience) {
                // Return to the best point and disturb a part of it.
                std::copy(best.begin(), best.end(), x);
                const int count = strength + rng.below(strength);
                for (int c = 0; c < count; ++c) x[rng.below(n)] ^= 1;
                restart();
                strength = strength < n / 4 ? strength + strength / 4 + 1 : std::max(4, n / 40);
                local = energy;
                idle = 0;
            }
        }
        std::copy(best.begin(), best.end(), x);
        steps = step;
        return evaluate();  // without accumulated rounding
    }

    // Simulated annealing over the whole time slice. Good first step for large sparse models.
    double cool(double seconds, std::int64_t& steps) {
        energy = evaluate();
        std::vector<double> width(n);
        for (int i = 0; i < n; ++i) {
            double sum = linear[i] * linear[i] * 0.25;
            for (auto k = start[i]; k < start[i + 1]; ++k) sum += value[k] * value[k];
            width[i] = std::sqrt(sum);
        }
        std::nth_element(width.begin(), width.begin() + n / 2, width.end());
        const double hot = 0.8 * std::max(width[n / 2], 1e-9);
        const auto begin = Clock::now();
        std::vector<unsigned char> best(x, x + n);
        double record = energy, heat = hot;
        while (true) {
            const double part =
                std::chrono::duration<double>(Clock::now() - begin).count() / seconds;
            if (part >= 1) break;
            heat = hot * std::max(1e-3, (1 - part) * (1 - part));
            for (int i = 0; i < n; ++i) {
                const double g = gain[i];
                if (g > 0 && (g > 16 * heat || rng.unit() >= std::exp(-g / heat))) continue;
                energy += g;
                gain[i] = -g;
                const double direction = x[i] ? -1.0 : 1.0;
                x[i] ^= 1;
                for (auto k = start[i]; k < start[i + 1]; ++k) {
                    const int j = index[k];
                    gain[j] += direction * (x[j] ? -value[k] : value[k]);
                }
            }
            step += n;
            if (part > 0.5 && energy < record - 1e-9) {
                record = energy;
                std::copy(x, x + n, best.begin());
            }
        }
        std::copy(best.begin(), best.end(), x);
        steps = step;
        return evaluate();
    }

  private:
    static constexpr int size = 64, ringSize = 64;
    const int n;
    const std::int64_t* start;
    const std::int32_t* index;
    const double *value, *linear;
    unsigned char* x;
    Random rng;
    std::vector<double> gain, key;  // key is the gain, or infinity while a flip is forbidden
    std::vector<unsigned char> fixed;
    const int blocks;
    std::vector<double> low, any;
    std::vector<unsigned char> dirty;
    std::vector<int> changed;
    std::vector<std::vector<int>> ring;
    std::int64_t step = 0;
    double energy = 0;

    double evaluate() {
        double total = 0;
        for (int i = 0; i < n; ++i) {
            double pairs = 0;
            for (auto k = start[i]; k < start[i + 1]; ++k)
                if (x[index[k]]) pairs += value[k];
            const double field = linear[i] + pairs;
            gain[i] = x[i] ? -field : field;
            if (x[i]) total += linear[i] + 0.5 * pairs;
        }
        return total;
    }
    void restart() {
        energy = evaluate();
        std::fill(fixed.begin(), fixed.end(), 0);
        for (auto& slot : ring) slot.clear();
        key = gain;
        changed.clear();
        for (int b = 0; b < blocks; ++b) {
            dirty[b] = 1;
            changed.push_back(b);
        }
    }
    void touch(int i) {
        const int b = i / size;
        if (!dirty[b]) {
            dirty[b] = 1;
            changed.push_back(b);
        }
    }
    void clean() {
        for (int b : changed) {
            const int begin = b * size, end = std::min(n, begin + size);
            double free = kInf, all = kInf;
            const double *k = key.data(), *g = gain.data();
            for (int i = begin; i < end; ++i) free = k[i] < free ? k[i] : free;
            for (int i = begin; i < end; ++i) all = g[i] < all ? g[i] : all;
            low[b] = free;
            any[b] = all;
            dirty[b] = 0;
        }
        changed.clear();
    }
    // A random variable among those that attain the minimum.
    int select(const std::vector<double>& minima, const std::vector<double>& source, double wanted) {
        const double limit = wanted + 1e-12 * std::max(1.0, std::fabs(wanted));
        int seen = 0, block = 0;
        for (int b = 0; b < blocks; ++b)
            if (minima[b] <= limit && rng.below(++seen) == 0) block = b;
        int chosen = 0;
        seen = 0;
        const int begin = block * size, end = std::min(n, begin + size);
        for (int i = begin; i < end; ++i)
            if (source[i] <= limit && rng.below(++seen) == 0) chosen = i;
        return chosen;
    }
    void flip(int i) {
        energy += gain[i];
        gain[i] = -gain[i];
        const double direction = x[i] ? -1.0 : 1.0;
        x[i] ^= 1;
        for (auto k = start[i]; k < start[i + 1]; ++k) {
            const int j = index[k];
            gain[j] += direction * (x[j] ? -value[k] : value[k]);
            if (!fixed[j]) key[j] = gain[j];
            touch(j);
        }
    }
    void hold(int i, int steps) {
        // An aspired variable may still sit in an older slot. Its latest slot counts.
        fixed[i] = static_cast<unsigned char>(1 + (step + steps) % ringSize);
        key[i] = kInf;
        ring[(step + steps) % ringSize].push_back(i);
        touch(i);
    }
    void release() {
        auto& slot = ring[step % ringSize];
        for (int i : slot)
            if (fixed[i] == 1 + step % ringSize) {
                fixed[i] = 0;
                key[i] = gain[i];
                touch(i);
            }
        slot.clear();
    }
};

// A typed view of a contiguous Python buffer.
template <class T>
struct View {
    Py_buffer buffer{};
    bool held = false;
    bool take(PyObject* object, Py_ssize_t count, bool writable = false) {
        const int flags = writable ? PyBUF_CONTIG : PyBUF_CONTIG_RO;
        if (PyObject_GetBuffer(object, &buffer, flags) != 0) return false;
        held = true;
        if (buffer.itemsize != static_cast<Py_ssize_t>(sizeof(T)) ||
            buffer.len != count * static_cast<Py_ssize_t>(sizeof(T))) {
            PyErr_SetString(PyExc_ValueError, "buffer has the wrong type or length");
            return false;
        }
        return true;
    }
    T* data() const { return static_cast<T*>(buffer.buf); }
    ~View() {
        if (held) PyBuffer_Release(&buffer);
    }
};

struct ReleaseGIL {
    PyThreadState* saved = PyEval_SaveThread();
    ~ReleaseGIL() { PyEval_RestoreThread(saved); }
};

bool sparse(const std::int64_t* start, const std::int32_t* index, int major, int minor,
            Py_ssize_t entries) {
    if (start[0] != 0 || start[major] != entries) return false;
    for (int i = 0; i < major; ++i)
        if (start[i] > start[i + 1]) return false;
    for (Py_ssize_t k = 0; k < entries; ++k)
        if (index[k] < 0 || index[k] >= minor) return false;
    return true;
}

PyObject* py_qubo(PyObject*, PyObject* args) {
    int n;
    Py_ssize_t entries;
    PyObject *start, *index, *value, *linear, *point;
    double seconds;
    unsigned long long seed;
    int anneal;
    if (!PyArg_ParseTuple(args, "inOOOOOdKp", &n, &entries, &start, &index, &value, &linear, &point,
                          &seconds, &seed, &anneal))
        return nullptr;
    View<std::int64_t> s;
    View<std::int32_t> i;
    View<double> v, c;
    View<unsigned char> x;
    if (n < 1 || entries < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid size");
        return nullptr;
    }
    if (!s.take(start, n + 1) || !i.take(index, entries) || !v.take(value, entries) ||
        !c.take(linear, n) || !x.take(point, n, true))
        return nullptr;
    if (!sparse(s.data(), i.data(), n, n, entries) || !(seconds > 0)) {
        PyErr_SetString(PyExc_ValueError, "invalid matrix or time");
        return nullptr;
    }
    double energy = 0;
    std::int64_t steps = 0;
    try {
        ReleaseGIL unlocked;
        Tabu search(n, s.data(), i.data(), v.data(), c.data(), x.data(), seed);
        energy = anneal ? search.cool(seconds, steps) : search.run(seconds, steps);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    return Py_BuildValue("dL", energy, static_cast<long long>(steps));
}

PyMethodDef methods[] = {
    {"qubo", py_qubo, METH_VARARGS, "Search for one time slice. Updates the point in place."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", "Optional native QUBO search.", -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
}  // namespace

PyMODINIT_FUNC PyInit__native() { return PyModule_Create(&module); }
