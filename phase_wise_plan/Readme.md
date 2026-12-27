## 🗺️ Phase-Wise Development Plan

All six phases are done. The notebooks in each `phase_*` folder are the learning log (how each idea was first written). The maintained code is in `package_file/package_file/src/NLA_athsh/`, and it is tested in `tests/`. What each function does is in [`docs/FUNCTIONS.md`](../docs/FUNCTIONS.md).

| Phase | Topic | Status |
| :--- | :--- | :--- |
| 1 | Vector space foundations | ✅ Done |
| 2 | Matrix architectures | ✅ Done |
| 3 | Row reductions and linear solvers | ✅ Done |
| 4 | Matrix decompositions | ✅ Done |
| 5 | Spectral theory and eigensolvers | ✅ Done |
| 6 | Applied mathematics | ✅ Done |

### 🔹 Phase 1: Vector Space Foundations
* **Features:** $N$-dimensional vectors, core geometric utilities (magnitude, dot product, cosine of the angle, normalisation) and component-wise arithmetic.
* **Code:** `vec` class (`vector_engine/__init__.py`) and the Julia backend (`vector_engine/backend2.jl`).

### 🔹 Phase 2: Matrix Architectures
* **Features:** the `mat` class, indexing (`A[i, j]`), rows and columns, transpose, trace, matrix addition, subtraction and multiplication, scalar operations, and conversion to and from NumPy (`to_mat`, `to_numpy`).
* **Code:** `matrix_engine/__init__.py` (Python) and `matrix_engine/backend.jl` (`matmult`, `add`, `sub`, `scale`, `transpose_`, `trace`).

### 🔹 Phase 3: Row Reductions and Linear Solvers
* **Features:** Gaussian elimination (`ref`), reduced row echelon form (`rref`), determinant, inverse, and a solver for $Ax = b$ (`solveLSE`, `solve`) with three modes (GE, LU, QR). It tells apart a unique solution, infinitely many solutions (with the null-space basis) and no solution. Forward and back substitution.
* **Code:** `matrix_engine/RDIS.jl` and `matrix_engine/substitutions.jl`.

### 🔹 Phase 4: Matrix Decompositions
* **Features:** numerically stable factorisations:
  * **LU** with partial pivoting ($PA = LU$).
  * **QR** by Householder reflections ($A = QR$).
  * **SVD** by Golub-Kahan bidiagonalisation and implicit shifted QR steps ($A = U\Sigma V^T$), plus `rank` and `pseudo_inv`.
* **Code:** `decompositions/LU_QR.jl` and `decompositions/SVD.jl`.

### 🔹 Phase 5: Spectral Theory and Eigensolvers
* **Features:** eigenvalues (Hessenberg reduction, then QR iterations with a Wilkinson shift) and eigenvectors (null space of $A - \lambda I$). Known limit: the shift is real, so some matrices with complex eigenvalues of the same size do not converge.
* **Code:** `eigen/eigen.jl`.

### 🔹 Phase 6: Applied Mathematics
* **Features:** **linear regression** (least squares) with three methods: normal equations, QR and SVD, and `predict`. Runge-Kutta was planned for this phase and was dropped to keep the project small.
* **Code:** `applied_mathematics/linear_regression.jl`.

### ✅ Beyond the phases
* **Tests:** `tests/` (pytest, 282 passed and 7 known gaps).
* **Benchmarks:** `benchmarks/` (speed, memory, stability and robustness against NumPy and Julia's `LinearAlgebra`).
* **Docs:** `docs/` (installation guide and function guide).
