# Robustness: NumPy vs Julia LinearAlgebra vs NLA



## Environment

- date: 2026-12-27
- machine: Windows-11-10.0.26300-SP0, 16 logical CPUs
- Python 3.13.5, NumPy 2.1.3
- Julia 1.11.9 (1 Julia threads, 8 BLAS threads)

## 1. Behaviour on awkward input

NLA's `solve` is called with its default mode (QR). `raises` and `says` are honest outcomes. `returns NaN/Inf` and `WRONG` are silent bad answers.

| input | NumPy | Julia LA | NLA |
|---|---|---|---|
| solve: singular system, many solutions | raises LinAlgError: Singular matrix | raises JuliaError: LinearAlgebra.SingularException(2) | says: infinite soln |
| solve: singular system, no solution | raises LinAlgError: Singular matrix | raises JuliaError: LinearAlgebra.SingularException(2) | says: No solution exists |
| solve: NaN in the matrix | returns NaN/Inf | raises JuliaError: ArgumentError: matrix contains Infs or N | returns NaN/Inf |
| solve: Inf in the matrix | ok | raises JuliaError: ArgumentError: matrix contains Infs or N | says: infinite soln |
| solve: cond(A) = 1e17 | ok (error 2e+00) | ok (error 7e-01) | says: infinite soln |
| solve: Hilbert 13 x 13 (cond 1e18) | ok (error 2e+00) | ok (error 3e+01) | says: infinite soln |
| solve: every entry times 1e200 | ok (error 7e-17) | ok (error 7e-17) | returns NaN/Inf |
| solve: every entry times 1e-200 | ok (error 0e+00) | ok (error 0e+00) | WRONG (residual 4e-02) |
| solve: b has the wrong height | raises ValueError: solve1: Input operand 1 has a mismatch i | raises JuliaError: DimensionMismatch: arguments must have t | raises JuliaError: ArgumentError: A and b must have the sam |
| inverse of a singular matrix | raises LinAlgError: Singular matrix | raises JuliaError: LinearAlgebra.SingularException(2) | says: Inverse Do Not Exist |
| det of a singular matrix (true value 0) | ok | ok | ok |
| rank of a 6 x 5 matrix of rank 2 | ok | ok | ok |
| regression with a duplicated feature | ok | ok | raises JuliaError: ArgumentError: The features are linearly |
| eigenvalues of a defective matrix (2, 2) | ok | ok | ok |
| eigenvalues of a cyclic permutation (cube roots of 1) | ok | ok | raises JuliaError: QR algorithm failed to converge at subma |
| length of the vector (1e200, 1e200) | WRONG (inf) | ok | WRONG (inf) |
| length of the vector (1e-200, 1e-200) | WRONG (0.0) | ok | WRONG (0.0) |

## 2. Random cases against NumPy (50 per row)

Each row is many small random problems (sizes 1 to 8). A case counts as OK when NLA's answer agrees with NumPy's (or satisfies the defining equations) and no error is raised. NumPy and Julia are the referees here, so only NLA's column is shown. Fixed seed: the cases are the same on every run.

| category | OK | rate | first failing case numbers |
|---|---|---|---|
| solve GE, well-conditioned square | 50/50 | 100.0% | - |
| solve LU, well-conditioned square | 50/50 | 100.0% | - |
| solve QR, well-conditioned square | 50/50 | 100.0% | - |
| inverse, well-conditioned | 50/50 | 100.0% | - |
| LU: PA = LU and rank | 50/50 | 100.0% | - |
| QR: A = QR, Q orthogonal | 50/50 | 100.0% | - |
| SVD: A = U S V', singular values, rank | 50/50 | 100.0% | - |
| rank of a rank-deficient matrix, by SVD | 50/50 | 100.0% | - |
| rank of a rank-deficient matrix, by ref | 50/50 | 100.0% | - |
| rank of a rank-deficient matrix, by LU | 50/50 | 100.0% | - |
| regression normal | 50/50 | 100.0% | - |
| regression QR | 50/50 | 100.0% | - |
| regression SVD | 50/50 | 100.0% | - |
| eigenvalues, symmetric | 50/50 | 100.0% | - |
| eigenvalues, general (non-symmetric) | 50/50 | 100.0% | - |

The case numbers are repeatable: with the same seed, case k is the same problem on every run.
