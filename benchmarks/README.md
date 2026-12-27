# Benchmarks

Tests (in `tests/`) say whether the library is **correct**. Benchmarks say how it **compares** with other libraries:
how fast it is, how much memory it uses, how accurate it stays on hard problems, and how it behaves on awkward input.

Every benchmark compares three things:

| name | what it is |
|---|---|
| **NumPy** | `np.linalg.*`, compiled LAPACK called from Python |
| **Julia LA** | Julia's own `LinearAlgebra`, compiled LAPACK called inside Julia |
| **NLA** | this package, called from Python (what a user gets) |

For speed and memory there is a fourth number, **NLA (Julia)**: the package's Julia function called inside Julia, without
Python. The gap between NLA (Julia) and NLA (Python) is the cost of the Python <-> Julia bridge. The gap between
NLA (Julia) and Julia LA is the cost of the algorithm and of `Matrix{Number}` storage.

## Run

```
pip install numpy
python benchmarks/run_all.py            # all four, a few minutes (the speed run is the long one)
python benchmarks/run_all.py --quick    # shorter
```

or one at a time:

| script | question | output |
|---|---|---|
| `bench_speed.py` | How long does each operation take, and how does the time grow with n? | `results/speed.md` |
| `bench_memory.py` | How many bytes does a matrix and an operation need? | `results/memory.md` |
| `bench_stability.py` | How does the error grow with the condition number? | `results/stability.md` |
| `bench_robustness.py` | What happens on singular, NaN, huge, tiny and random input? | `results/robustness.md` |

Options: `bench_speed.py --sizes 16 64 --only SVD QR`, `bench_memory.py --n 128`, `bench_robustness.py --cases 500`.

## How to read the results

* A from-scratch library will not beat LAPACK. Look at **how the time grows** (the exponent should be near 3 for dense
  algorithms) and at **accuracy**, which is about the algorithm and not about optimisation.
* Numbers depend on the machine. Each results file starts with the machine, the library versions and the thread counts.
  Compare results only from the same file.
* Timings are the best of a few runs after a warm-up call. Julia compiles a function on its first call, so that cost
  is reported separately (section 1 of the speed results).
* `NumPy` has no LU or ref without SciPy, so those cells are empty.

## Files

* `common.py`: the operations compared, the test inputs, timing and the report writer.
* `bench_helpers.jl`: small Julia helpers (timing inside Julia, allocation counting, Julia LinearAlgebra wrappers).
* `results/`: the saved tables (generated, and committed so they can be linked from the main README).
