# NLA_athsh: Function Guide

Every function of the library, what it returns, and a short example. For installing the package see [INSTALL.md](INSTALL.md).

```python
from NLA_athsh import mat, vec, identity, zeros, to_mat
```

## Contents

1. [Conventions](#1-conventions)
2. [Vectors (`vec`)](#2-vectors-vec)
3. [Making and reading matrices](#3-making-and-reading-matrices)
4. [Matrix arithmetic](#4-matrix-arithmetic)
5. [Row reduction, solving, inverse, determinant](#5-row-reduction-solving-inverse-determinant)
6. [Decompositions: LU, QR, SVD](#6-decompositions-lu-qr-svd)
7. [Eigenvalues and eigenvectors](#7-eigenvalues-and-eigenvectors)
8. [Linear regression](#8-linear-regression)
9. [What to expect when something goes wrong](#9-what-to-expect-when-something-goes-wrong)

---

## 1. Conventions

* Indices start at **0**, as in Python: `A[0, 0]` is the top-left entry.
* `mat(row1, row2, ...)`: every argument is one row. A **column** is a `mat` with one entry in each row: `mat([3], [5])`.
* Most functions return a new `mat` or `vec` and leave the input unchanged. `A[i, j] = x` is the one function that changes a matrix.
* A `mat` lives in Julia. `A.iter()` gives the underlying Julia matrix. To work with it in NumPy, use `to_mat` and `to_numpy` (section 3).
* Results that are numbers (`det`, `trace`, `rank`, `mag`, `dot`) are plain numbers.

---

## 2. Vectors (`vec`)

```python
u = vec(1, 2, 2)
v = vec(2, 0, 1)
```

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `vec(*components)` | Makes a vector from its components. | `vec` |
| `u.len()` | Number of components. | int |
| `u + v`, `u - v` | Component-wise sum and difference. The dimensions must match, otherwise an error is raised. | `vec` |
| `u.scale(a)` | Multiplies every component by `a`. `scale()` with no argument gives a copy. | `vec` |
| `u.mag()` | Euclidean length. | number |
| `u.dot(v)` | Dot product. The dimensions must match. | number |
| `u.cosine(v)` | Cosine of the angle between `u` and `v`. | number |
| `u.normalise()` | The vector scaled to length 1. | `vec` |
| `u.get_vec()` | The underlying Julia vector. | Julia vector |

```python
u.mag()            # 3.0
u.dot(v)           # 4
u.cosine(v)        # 4 / (3 * sqrt(5))
```

Limit: `mag()` and `normalise()` square the entries, so they overflow near 1e200 and underflow near 1e-200.

---

## 3. Making and reading matrices

```python
A = mat([1, 2, 3], [4, 5, 6])       # 2 x 3
I = identity(3)                     # 3 x 3 identity
Z = zeros(2, 4)                     # 2 x 4 zeros
```

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `mat(*rows)` | Makes a matrix from rows (lists of numbers). | `mat` |
| `identity(n)` | The n x n identity matrix. | `mat` |
| `zeros(m, n)` | An m x n matrix of zeros. | `mat` |
| `to_mat(array)` | A NumPy array becomes a `mat` (stored as `Float64`, fast). A 1-D array of length N becomes an N x 1 column. Needs NumPy. | `mat` |
| `A.to_numpy(copy=True)` | A NumPy array. With `copy=False` NumPy shares the memory with the `mat` (it works only for matrices made by `to_mat`). Needs NumPy. | ndarray |
| `A.dim()` | `(rows, columns)`. | tuple |
| `len(A)` | Number of rows. | int |
| `A[i, j]` | One entry. An index outside the matrix raises `IndexError`. | number |
| `A[i, j] = x` | Changes one entry (in place). | - |
| `A.row(i)` | Row `i` as a 1 x n matrix. | `mat` |
| `A.col(j)` | Column `j` as an m x 1 matrix. | `mat` |

```python
A[1, 2]            # 6
A.row(0)           # [1 2 3]
A.col(2)           # the column [3, 6]
import numpy as np
B = to_mat(np.random.rand(4, 4))
B.to_numpy()
```

`mat([[1, 2], [3, 4]])` (a list of lists as one argument) is **not** the way. Give each row as a separate argument.

---

## 4. Matrix arithmetic

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `A + B`, `A - B` | Sum and difference (the shapes must match). | `mat` |
| `A * B` | **Matrix product** when `B` is a matrix. The inner dimensions must match. | `mat` |
| `A * 3`, `3 * A`, `A.scale(3)` | Every entry times 3. | `mat` |
| `A / 2` | Every entry divided by 2. | `mat` |
| `-A` | Every entry negated. | `mat` |
| `A.transpose()` | The transpose. | `mat` |
| `A.trace()` | Sum of the diagonal (square matrices). | number |

```python
A = mat([1, 2], [3, 4])
B = mat([0, 1], [1, 0])
A * B              # [[2, 1], [4, 3]]
A.transpose()      # [[1, 3], [2, 4]]
A.trace()          # 5
```

Not implemented: `A @ B` and `A == B`. Use `A * B`, and compare entries.

---

## 5. Row reduction, solving, inverse, determinant

### Row echelon forms

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `A.ref()` | Row echelon form (Gaussian elimination). | `(mat, rank, nullity)` |
| `A.rref()` | Reduced row echelon form. | `(mat, rank, nullity)` |

```python
R, rank, nullity = A.rref()
```

### Solving A x = b

```python
A = mat([2, 1], [1, 3])
b = mat([3], [5])
result = A.solve(b)                  # default mode "QR"
result = A.solve(b, mode="LU")       # or "GE"
```

`solve(b, mode)` solves A x = b. `solveLSE(mode)` does the same for an **augmented** matrix [A | b] (`A.augment(b)` builds it). The three modes are `"GE"` (Gaussian elimination), `"LU"` and `"QR"`. The answer has one of three forms:

| Situation | What you get |
| :--- | :--- |
| One solution | `("Unique solution", x)` where `x` is a column `mat` |
| Many solutions | `("infinite soln", x0, [v1, v2, ...])`: a particular solution and the basis vectors of the null space, so every solution is `x0 + c1 v1 + c2 v2 + ...` |
| No solution | the text `"No solution exists"` |

```python
status, x = A.solve(b)               # x is [0.8, 1.4]
```

Equations that are numerically dependent (condition number around 1e14 or more) are treated as singular, so you get the "infinite soln" or "No solution" form, not a number.

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `A.augment(b)` | Adds the column `b` as the last column: [A \| b]. | `mat` |
| `A.back_substitution(c)` | Solves R x = c when `A` is upper triangular. | `mat` |
| `A.forward_substitution(b)` | Solves L y = b when `A` is lower triangular. | `mat` |

### Inverse and determinant

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `A.inverse()` | The inverse. For a singular matrix it returns the **text** `"Inverse Do Not Exist"`. | `mat` or text |
| `A.det()` | Determinant (square matrices). | number |

```python
inv = A.inverse()
if isinstance(inv, str):
    print(inv)                       # the matrix is singular
```

---

## 6. Decompositions: LU, QR, SVD

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `A.LU()` | LU with partial pivoting: `P A = L U`. | `(P, L, U, rank)` |
| `A.QR()` | QR by Householder reflections: `A = Q R`. `Q` is the full m x m orthogonal matrix and `R` is m x n upper triangular. | `(Q, R)` |
| `A.SVD()` | Singular value decomposition (Golub-Kahan): `A = U S V'`. The singular values on the diagonal of `S` are sorted from large to small. Note that `V` is returned, not `V'`. | `(U, S, V, rank)` |
| `A.rank()` | Rank, from the SVD. | int |
| `A.pseudo_inv()` | Moore-Penrose pseudo-inverse, from the SVD. | `mat` |

```python
P, L, U, rank = A.LU()
Q, R = A.QR()
U, S, V, rank = A.SVD()
A_plus = A.pseudo_inv()
```

To check a result: `P * A` should equal `L * U`, `Q * R` should equal `A`, and `U * S * V.transpose()` should equal `A` (up to about 1e-15 relative error).

---

## 7. Eigenvalues and eigenvectors

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `A.eigenvalues()` | The eigenvalues (Hessenberg form, then QR iterations with a Wilkinson shift). They can be complex. | list of numbers |
| `A.eigenvectors()` | The eigenvectors, found from the null space of `A - lambda I`. A repeated eigenvalue is handled once, so its eigenvectors are not listed twice. | list of `mat` |
| `A.eigen()` | Both at once. | `(vectors, values)` |

```python
S = mat([2, 1], [1, 2])
vectors, values = S.eigen()          # values: 3 and 1
```

Limit: for a non-symmetric matrix with complex eigenvalues of the same size (for example a cyclic permutation matrix) the iteration may not converge, and an error is raised. Symmetric matrices are reliable.

---

## 8. Linear regression

`X` is a matrix with one row for each sample and one column for each feature. `y` is a column with one value for each sample.

| Function | What it does | Returns |
| :--- | :--- | :--- |
| `X.linear_regression(y, mode="QR", intercept=True)` | Least squares: the coefficients `b` that minimise the sum of (y - X b)^2. With `intercept=True` a column of ones is added, and the **first** coefficient is the intercept. | column `mat` |
| `X.predict(b, intercept=True)` | The predictions for the rows of `X`. | column `mat` |

The three modes:

| `mode` | Method | When to use |
| :--- | :--- | :--- |
| `"QR"` (default) | `R b = Q'y` by back substitution | accurate; needs at least as many samples as coefficients |
| `"normal"` | normal equations `(X'X) b = X'y` | fastest, but it squares the condition number, so it loses about twice as many digits |
| `"SVD"` | pseudo-inverse | also works when the features are dependent |

```python
X = mat([1], [2], [3], [4])
y = mat([3], [5], [7], [9])
b = X.linear_regression(y)           # [1, 2]: y = 1 + 2 x
X.predict(b)                         # [3, 5, 7, 9]
```

---

## 9. What to expect when something goes wrong

| Situation | What happens |
| :--- | :--- |
| Shapes do not match (`+`, `*`, `solve`, ...) | a Julia error (`JuliaError`) |
| Index outside the matrix | `IndexError` |
| Singular system in `solve` | `"infinite soln"` or `"No solution exists"` (no exception) |
| Singular matrix in `inverse` | the text `"Inverse Do Not Exist"` |
| Features dependent in `linear_regression` with `"normal"` | an error that tells you to use `mode="SVD"` |
| Eigenvalue iteration does not converge | an error ("QR algorithm failed to converge") |
| `to_mat` / `to_numpy` without NumPy | an `ImportError`: install it with `pip install numpy` |
| `A @ B`, `A == B` | not implemented |
