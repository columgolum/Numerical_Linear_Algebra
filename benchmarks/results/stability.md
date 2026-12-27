# Numerical stability: NumPy vs Julia LinearAlgebra vs NLA

Errors are relative (|computed - true| / |true|) or scaled by |A|. Smaller is better. All matrices are 20 x 20 unless stated.

## Environment

- date: 2026-12-27
- machine: Windows-11-10.0.26300-SP0, 16 logical CPUs
- Python 3.13.5, NumPy 2.1.3
- Julia 1.11.9 (1 Julia threads, 8 BLAS threads)

## 1. Solving A x = b while the condition number grows

The true solution is a random x; b = A x. Error = |x_computed - x| / |x|.

| cond(A) | cond * eps | NumPy | Julia LA | NLA GE | NLA LU | NLA QR |
|---|---|---|---|---|---|---|
| 1e+00 | 2e-16 | 3.2e-16 | 5.0e-16 | 4.1e-16 | 3.8e-16 | 4.0e-16 |
| 1e+02 | 2e-14 | 9.8e-16 | 3.0e-15 | 1.7e-15 | 1.2e-15 | 4.7e-15 |
| 1e+04 | 2e-12 | 9.6e-14 | 6.2e-14 | 4.5e-14 | 8.9e-14 | 2.2e-13 |
| 1e+06 | 2e-10 | 3.1e-12 | 4.4e-12 | 4.8e-12 | 4.1e-12 | 2.1e-11 |
| 1e+08 | 2e-08 | 7.4e-10 | 1.0e-09 | 6.8e-10 | 1.6e-09 | 2.4e-09 |
| 1e+10 | 2e-06 | 4.4e-08 | 1.6e-07 | 1.5e-07 | 1.4e-07 | 8.5e-07 |
| 1e+12 | 2e-04 | 2.7e-06 | 3.8e-06 | 3.6e-06 | 3.4e-06 | 4.5e-06 |
| 1e+14 | 2e-02 | 1.0e-03 | 5.3e-04 | 'infinite soln' | 1.6e-03 | 'infinite soln' |
| 1e+16 | 2e+00 | 1.6e-02 | 2.4e-02 | 'infinite soln' | 'infinite soln' | 'infinite soln' |

## 2. Hilbert matrices (a classic ill-conditioned family)

H[i, j] = 1 / (i + j + 1). The true solution is x = (1, ..., 1).

| n | cond(H) | NumPy | Julia LA | NLA GE | NLA LU | NLA QR |
|---|---|---|---|---|---|---|
| 4 | 2e+04 | 3.9e-13 | 4.2e-13 | 3.9e-13 | 1.4e-13 | 7.7e-13 |
| 6 | 1e+07 | 4.8e-10 | 3.9e-10 | 4.8e-10 | 8.0e-10 | 1.6e-10 |
| 8 | 2e+10 | 2.7e-07 | 1.6e-07 | 2.6e-07 | 3.2e-07 | 6.2e-07 |
| 10 | 2e+13 | 2.6e-04 | 2.6e-04 | 2.6e-04 | 1.3e-04 | 7.1e-04 |
| 12 | 2e+16 | 4.5e-01 | 3.2e-01 | 'infinite soln' | 'infinite soln' | 'infinite soln' |

## 3. Factorisations: backward error and orthogonality

Backward error = |A - factors| / |A|. A good algorithm keeps it near 1e-16 whatever the condition number. NumPy has no LU. For SVD the singular values are compared with NumPy's (so NumPy shows 'ref').

| cond(A) | measure | NumPy | Julia LA | NLA |
|---|---|---|---|---|
| 1e+00 | LU  \|PA - LU\| / \|A\| | - | 3.1e-16 | 3.0e-16 |
| 1e+00 | QR  \|A - QR\| / \|A\| | 3.9e-16 | 4.3e-16 | 6.7e-16 |
| 1e+00 | QR  \|Q'Q - I\| | 2.0e-15 | 2.7e-15 | 3.3e-15 |
| 1e+00 | SVD \|A - U S V'\| / \|A\| | 7.9e-16 | 7.9e-16 | 1.1e-15 |
| 1e+00 | SVD singular values, max abs error | ref | 2.2e-16 | 6.7e-16 |
| 1e+04 | LU  \|PA - LU\| / \|A\| | - | 8.6e-17 | 1.1e-16 |
| 1e+04 | QR  \|A - QR\| / \|A\| | 4.3e-16 | 5.3e-16 | 4.4e-16 |
| 1e+04 | QR  \|Q'Q - I\| | 2.3e-15 | 2.5e-15 | 3.6e-15 |
| 1e+04 | SVD \|A - U S V'\| / \|A\| | 7.0e-15 | 6.9e-15 | 1.0e-15 |
| 1e+04 | SVD singular values, max abs error | ref | 2.2e-16 | 3.3e-16 |
| 1e+08 | LU  \|PA - LU\| / \|A\| | - | 8.7e-17 | 1.1e-16 |
| 1e+08 | QR  \|A - QR\| / \|A\| | 3.8e-16 | 5.6e-16 | 7.2e-16 |
| 1e+08 | QR  \|Q'Q - I\| | 2.5e-15 | 2.7e-15 | 4.3e-15 |
| 1e+08 | SVD \|A - U S V'\| / \|A\| | 2.2e-15 | 2.1e-15 | 2.0e-15 |
| 1e+08 | SVD singular values, max abs error | ref | 1.1e-16 | 3.3e-16 |
| 1e+12 | LU  \|PA - LU\| / \|A\| | - | 9.0e-17 | 7.6e-17 |
| 1e+12 | QR  \|A - QR\| / \|A\| | 3.0e-16 | 4.2e-16 | 4.3e-16 |
| 1e+12 | QR  \|Q'Q - I\| | 2.1e-15 | 2.7e-15 | 3.0e-15 |
| 1e+12 | SVD \|A - U S V'\| / \|A\| | 2.0e-15 | 2.0e-15 | 2.2e-15 |
| 1e+12 | SVD singular values, max abs error | ref | 8.3e-17 | 1.1e-16 |

## 4. Polynomial fit of exact data (Vandermonde matrix, 50 points)

y = Phi w with w = (1, ..., 1), so the true coefficients are known. Normal equations square the condition number (error about cond^2 * eps); QR and SVD do not (about cond * eps). 'refused' = the package raised an error because the columns look dependent at this condition number.

| degree | cond(Phi) | cond * eps | cond^2 * eps | NumPy | Julia LA | NLA normal | NLA QR | NLA SVD |
|---|---|---|---|---|---|---|---|---|
| 3 | 1e+02 | 3e-14 | 3e-12 | 1.6e-15 | 2.5e-15 | 2.8e-13 | 8.8e-15 | 4.1e-15 |
| 6 | 2e+04 | 4e-12 | 9e-08 | 1.0e-12 | 6.2e-13 | 5.7e-09 | 1.1e-13 | 2.6e-14 |
| 9 | 4e+06 | 8e-10 | 3e-03 | 8.7e-11 | 1.1e-10 | 1.1e-04 | 2.3e-10 | 4.2e-11 |
| 12 | 7e+08 | 2e-07 | 1e+02 | 1.6e-08 | 2.3e-08 | raises JuliaError | 2.3e-08 | 7.8e-09 |
