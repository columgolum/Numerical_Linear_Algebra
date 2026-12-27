# Mini Linear Algebra Library

A linear algebra library written from scratch in Julia, with a Python interface. It is both a usable tool and a record of learning how the algorithms work.

---

## About Me

I'm **Atharv**. I am currently pursuing my B.Tech in ECE + AI/ML at the **Netaji Subhash University of Technology** (Batch of 2029).

**Core Interests:**

* Scientific Computing
* Machine Learning
* Linear Algebra
* Numerical Methods

**Contact Information:**

* **Email:**  atharv.shrivastava.ug25@nsut.ac.in
* **LinkedIn:** https://www.linkedin.com/in/atharv-shrivastav-535871312?utm_source=share_via&utm_content=profile&utm_medium=member_android

---

## Project Overview

The library covers vectors, matrices, row reduction and linear solvers, LU / QR / SVD, eigenvalues and eigenvectors, and linear regression. The goal is to understand the algorithms, not only to call them, so every algorithm is written by hand.

---

## Goals

* **Understanding first.** The code is written to be read. It is not meant to compete with NumPy on speed (see *Performance* below for the real numbers).
* **Hybrid architecture.** The algorithms are in **Julia**. The frontend is **Python**, with a small `mat` and `vec` interface (bridged with `juliacall`). NumPy is optional.
* **Accessibility.** The `mat` and `vec` objects are for students who think in mathematics and want to read, run and check the algorithms in Python.

---

## Documentation

* **[Installation guide](docs/INSTALL.md)**: install, first run, tests, common problems.
* **[Function guide](docs/FUNCTIONS.md)**: every function, what it returns, with examples. A PDF copy is in `docs/`.

---

## Quick start

```python
from NLA_athsh import mat, vec

A = mat([2, 1], [1, 3])            # every argument is one row
b = mat([3], [5])                  # a column

status, x = A.solve(b)             # ("Unique solution", mat)
P, L, U, rank = A.LU()             # P A = L U
Q, R = A.QR()                      # A = Q R
U, S, V, rank = A.SVD()            # A = U S V'
vectors, values = A.eigen()
```

---

## Repository Structure

* **`package_file/`:** the installable `NLA_athsh` package (`src/NLA_athsh/`: Python frontend, Julia backend).
* **`tests/`:** pytest suite. Run `pytest tests`.
* **`benchmarks/`:** speed, memory, stability and robustness against NumPy and Julia's `LinearAlgebra`. The results from the author's machine are in `benchmarks/results/`.
* **`docs/`:** installation and function guides.
* **`phase_wise_plan/`:** the development roadmap.
* **`phase[1]_Vectors/` ... `phase_6_AM/`:** the learning notebooks, one folder for each phase.

> **The notebooks are the learning log.** They show how each idea was first written, so some are older than the final code. `package_file/package_file/src/` is the maintained code, and it is tested in `tests/`.

---

## Current Progress

| Phase | Topic | Status |
| :--- | :--- | :--- |
| **Phase 1** | Vectors | Done |
| **Phase 2** | Matrices | Done |
| **Phase 3** | Row reduction and linear solvers | Done |
| **Phase 4** | Matrix decompositions (LU, QR, SVD) | Done |
| **Phase 5** | Eigenvalues and eigenvectors | Done |
| **Phase 6** | Applied maths: linear regression | Done |

---

## Testing

`pytest tests` runs 289 checks: **282 pass and 7 are marked as known gaps** (see Known limitations). The tests compare results with NumPy and with the defining equations (P A = L U, A = Q R, A v = lambda v), and also try awkward input: singular, rank-deficient, ill-conditioned and wrongly shaped matrices.

---

## Accuracy

Measured against NumPy and Julia's own `LinearAlgebra` on 20 x 20 matrices (tables in `benchmarks/results/stability.md`):

* LU, QR and SVD keep the backward error near 1e-16 for condition numbers up to 1e12, like LAPACK.
* Solving A x = b gives an error within a small factor of NumPy's up to condition number 1e12.
* For a numerically singular matrix (condition number about 1e14 or more) `solve` says `"infinite soln"`. NumPy returns an answer there, with an error of 1e-3 to 1e-1.

---

## Performance

This library is **not** a replacement for NumPy. NumPy and Julia use LAPACK, which is heavily optimised compiled code. A `mat` also normally stores `Matrix{Number}` (every entry boxed), which is slower than the `Matrix{Float64}` that `to_mat` creates.

64 x 64 matrices, best of 3, called from Python (Windows, Julia 1.11.9, Python 3.13). Tables for 16, 32 and 64 are in `benchmarks/results/speed.md`.

| Operation | NumPy | NLA (from Python) | Slower by |
| :--- | ---: | ---: | ---: |
| determinant | 81 µs | 0.65 ms | 8x |
| inverse | 157 µs | 1.5 ms | 10x |
| solve (LU) | 81 µs | 1.3 ms | 16x |
| QR | 405 µs | 3.9 ms | 10x |
| SVD | 865 µs | 6.3 ms | 7x |
| solve (QR) | 53 µs | 5.1 ms | 95x |
| eigenvalues, symmetric | 208 µs | 56 ms | 270x |
| eigenvalues, general | 978 µs | 540 ms | 550x |
| matrix product `A * B` | 35 µs | 21 ms | 610x |

The first call of each function also compiles it, which takes a few seconds (about 12 seconds in total on the author's machine). The Python <-> Julia bridge itself costs about 20 µs per call.

---

## Known limitations

* **General eigenvalues can fail.** The shifted QR algorithm keeps its shift real, so it may not converge when a matrix has complex eigenvalues of the same size (for example a cyclic permutation matrix). It then raises an error. Symmetric matrices are fine.
* **Very large or very small numbers.** `vec.mag()` and `normalise()` square the entries, so they overflow at about 1e200 and underflow at about 1e-200. `solve` gives NaN or a wrong answer when every entry is about 1e200 or 1e-200.
* **NaN is not detected.** A matrix with NaN gives NaN back and no error.
* **Not implemented:** `A @ B` (use `A * B`) and `A == B`.
* **Size.** It is meant for matrices up to about 100 x 100.
