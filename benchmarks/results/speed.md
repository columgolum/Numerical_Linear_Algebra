# Speed: NumPy vs Julia LinearAlgebra vs NLA

Times are the best of up to 3 runs after a warm-up call. 'NLA (Julia)' calls the package's Julia function directly inside Julia. 'NLA (Python)' is what a user of the package gets: the same call through the Python wrapper. Their difference is the cost of the Python <-> Julia bridge.

How to read the ratios: 'NLA / Julia LA' compares two Julia programs, so it measures the algorithm and the `Matrix{Number}` storage. 'NLA (Python) / NumPy' is what a user sees. Both LAPACK libraries are heavily optimised, compiled code, so a from-scratch library is expected to be much slower. The growth exponent (section 4) says more about the algorithm than the ratio does.

## Environment

- date: 2026-12-27
- machine: Windows-11-10.0.26300-SP0, 16 logical CPUs
- Python 3.13.5, NumPy 2.1.3
- Julia 1.11.9 (1 Julia threads, 8 BLAS threads)

## 1. First call (includes Julia's one-off compile time)

The first call of every Julia function compiles it. After that the timings below are steady-state. Each package function is called once on an 8 x 8 problem.

| operation | first call, NLA from Python |
|---|---|
| A * B | 86.31 ms |
| transpose | 48.63 ms |
| det | 481.64 ms |
| inverse | 395.94 ms |
| solve GE | 5.25 s |
| solve LU | 206.5 µs |
| solve QR | 140.8 µs |
| ref | 29.32 ms |
| LU | 393.51 ms |
| QR | 187.37 ms |
| SVD | 2.44 s |
| eigenvalues (symmetric) | 1.16 s |
| eigenvalues (general) | 447.8 µs |
| eigenvectors (symmetric) | 1.20 s |
| regression normal | 1.91 s |
| regression QR | 150.1 µs |
| regression SVD | 102.0 µs |

## 2. NumPy <-> mat conversion

`mat(*a.tolist())` goes through Python lists and boxes every entry. `to_mat` copies the array in one go. `to_numpy(copy=False)` shares the memory, so it copies nothing.

| n | mat(*a.tolist()) | to_mat | speed-up | mat -> list, entry by entry | to_numpy() | speed-up | to_numpy(copy=False) |
|---|---|---|---|---|---|---|---|
| 16 | 123.6 µs | 19.9 µs | 6.2x | 371.0 µs | 17.8 µs | 20.8x | 17.6 µs |
| 32 | 497.7 µs | 41.2 µs | 12.1x | 1.63 ms | 11.3 µs | 144.0x | 12.0 µs |
| 64 | 1.60 ms | 41.9 µs | 38.1x | 6.05 ms | 14.4 µs | 420.0x | 14.4 µs |

## 3. Timings, one table per size

Empty cells (-) mean the library has no such function, or the call failed (the error is shown). Operations that took longer than the budget at a smaller size are skipped at bigger sizes.

### n = 16

| operation | NumPy | Julia LA | NLA (Julia) | NLA (Python) | NLA / Julia LA | NLA (Python) / NumPy |
|---|---|---|---|---|---|---|
| A * B | 6.4 µs | 0.6 µs | 332.5 µs | 363.3 µs | 554.2x | 56.8x |
| transpose | 2.4 µs | 0.3 µs | 0.8 µs | 20.3 µs | 2.7x | 8.5x |
| det | 10.9 µs | 2.9 µs | 63.7 µs | 76.0 µs | 22.0x | 7.0x |
| inverse | 39.0 µs | 10.7 µs | 43.7 µs | 75.1 µs | 4.1x | 1.9x |
| solve GE | 73.6 µs | 3.3 µs | 40.1 µs | 83.1 µs | 12.2x | 1.1x |
| solve LU | 26.8 µs | 3.2 µs | 45.0 µs | 88.0 µs | 14.1x | 3.3x |
| solve QR | 27.1 µs | 3.5 µs | 82.8 µs | 141.4 µs | 23.7x | 5.2x |
| ref | - | 2.9 µs | 35.5 µs | 64.2 µs | 12.2x | - |
| LU | - | 2.8 µs | 39.8 µs | 92.9 µs | 14.2x | - |
| QR | 87.8 µs | 16.5 µs | 53.7 µs | 89.7 µs | 3.3x | 1.0x |
| SVD | 84.3 µs | 50.8 µs | 112.0 µs | 160.4 µs | 2.2x | 1.9x |
| eigenvalues (symmetric) | 28.0 µs | 29.1 µs | 398.0 µs | 402.0 µs | 13.7x | 14.4x |
| eigenvalues (general) | 109.6 µs | 141.8 µs | 2.50 ms | 2.35 ms | 17.6x | 21.5x |
| eigenvectors (symmetric) | 96.7 µs | 71.6 µs | 1.25 ms | 1.52 ms | 17.5x | 15.7x |
| regression normal | 42.8 µs | 4.8 µs | 19.6 µs | 56.6 µs | 4.1x | 1.3x |
| regression QR | 69.1 µs | 7.2 µs | 85.4 µs | 126.9 µs | 11.9x | 1.8x |
| regression SVD | 63.5 µs | 7.3 µs | 107.3 µs | 112.1 µs | 14.7x | 1.8x |

### n = 32

| operation | NumPy | Julia LA | NLA (Julia) | NLA (Python) | NLA / Julia LA | NLA (Python) / NumPy |
|---|---|---|---|---|---|---|
| A * B | 23.4 µs | 3.7 µs | 3.88 ms | 2.62 ms | 1049.9x | 111.9x |
| transpose | 3.3 µs | 2.2 µs | 2.6 µs | 21.0 µs | 1.2x | 6.4x |
| det | 28.1 µs | 8.2 µs | 138.4 µs | 145.1 µs | 16.9x | 5.2x |
| inverse | 49.3 µs | 19.1 µs | 177.5 µs | 215.1 µs | 9.3x | 4.4x |
| solve GE | 36.6 µs | 10.2 µs | 199.4 µs | 263.3 µs | 19.5x | 7.2x |
| solve LU | 34.5 µs | 14.9 µs | 216.8 µs | 280.9 µs | 14.6x | 8.1x |
| solve QR | 31.0 µs | 9.8 µs | 364.9 µs | 361.9 µs | 37.2x | 11.7x |
| ref | - | 13.5 µs | 184.9 µs | 223.5 µs | 13.7x | - |
| LU | - | 13.2 µs | 203.0 µs | 297.4 µs | 15.4x | - |
| QR | 96.8 µs | 41.8 µs | 395.8 µs | 527.0 µs | 9.5x | 5.4x |
| SVD | 239.7 µs | 199.0 µs | 1.09 ms | 1.14 ms | 5.5x | 4.7x |
| eigenvalues (symmetric) | 101.7 µs | 52.9 µs | 6.26 ms | 5.91 ms | 118.3x | 58.1x |
| eigenvalues (general) | 308.2 µs | 275.0 µs | 52.56 ms | 55.89 ms | 191.1x | 181.4x |
| eigenvectors (symmetric) | 667.4 µs | 176.6 µs | 11.55 ms | 15.21 ms | 65.4x | 22.8x |
| regression normal | 55.9 µs | 8.0 µs | 61.5 µs | 98.6 µs | 7.7x | 1.8x |
| regression QR | 56.5 µs | 7.8 µs | 1.39 ms | 1.40 ms | 178.2x | 24.9x |
| regression SVD | 43.9 µs | 9.4 µs | 1.21 ms | 1.10 ms | 128.4x | 25.0x |

### n = 64

| operation | NumPy | Julia LA | NLA (Julia) | NLA (Python) | NLA / Julia LA | NLA (Python) / NumPy |
|---|---|---|---|---|---|---|
| A * B | 34.9 µs | 32.4 µs | 23.23 ms | 21.38 ms | 717.0x | 612.5x |
| transpose | 5.8 µs | 31.3 µs | 32.9 µs | 48.3 µs | 1.1x | 8.3x |
| det | 81.1 µs | 45.8 µs | 629.4 µs | 651.1 µs | 13.7x | 8.0x |
| inverse | 157.3 µs | 129.7 µs | 1.36 ms | 1.50 ms | 10.5x | 9.5x |
| solve GE | 105.0 µs | 51.6 µs | 698.5 µs | 758.4 µs | 13.5x | 7.2x |
| solve LU | 81.0 µs | 50.4 µs | 976.3 µs | 1.27 ms | 19.4x | 15.7x |
| solve QR | 53.2 µs | 59.5 µs | 5.10 ms | 5.06 ms | 85.7x | 95.2x |
| ref | - | 38.4 µs | 612.7 µs | 722.2 µs | 16.0x | - |
| LU | - | 33.9 µs | 665.5 µs | 902.9 µs | 19.6x | - |
| QR | 405.0 µs | 113.9 µs | 3.25 ms | 3.92 ms | 28.6x | 9.7x |
| SVD | 865.1 µs | 1.52 ms | 7.34 ms | 6.29 ms | 4.8x | 7.3x |
| eigenvalues (symmetric) | 207.5 µs | 259.3 µs | 66.81 ms | 55.82 ms | 257.7x | 269.0x |
| eigenvalues (general) | 977.6 µs | 898.0 µs | 532.08 ms | 540.41 ms | 592.5x | 552.8x |
| eigenvectors (symmetric) | 445.8 µs | 527.0 µs | 124.63 ms | 129.26 ms | 236.5x | 290.0x |
| regression normal | 215.0 µs | 44.2 µs | 280.8 µs | 332.5 µs | 6.4x | 1.5x |
| regression QR | 77.9 µs | 16.3 µs | 6.19 ms | 6.50 ms | 379.6x | 83.4x |
| regression SVD | 95.1 µs | 20.0 µs | 7.70 ms | 3.86 ms | 385.2x | 40.6x |

*ref:* NumPy has no ref. Julia's lu is the closest job (about the same work).

*LU:* NumPy has no LU without SciPy.

*regression normal:* NumPy and Julia use their own least-squares solvers (QR / SVD based), not the normal equations.

## 4. How the time grows with n

time ~ n^p. Dense algorithms such as LU, QR, SVD and the solvers should have p close to 3 (larger sizes are better, because small sizes are dominated by fixed overhead). A p near 4 means an extra loop of length n.

Exponent between n = 32 and n = 64.

| operation | NumPy | Julia LA | NLA (Julia) |
|---|---|---|---|
| A * B | - | - | 2.58 |
| transpose | - | - | - |
| det | - | - | 2.19 |
| inverse | - | - | 2.94 |
| solve GE | - | - | 1.81 |
| solve LU | - | - | 2.17 |
| solve QR | - | - | 3.80 |
| ref | - | - | 1.73 |
| LU | - | - | 1.71 |
| QR | - | - | 3.04 |
| SVD | 1.85 | 2.93 | 2.75 |
| eigenvalues (symmetric) | 1.03 | - | 3.42 |
| eigenvalues (general) | 1.67 | 1.71 | 3.34 |
| eigenvectors (symmetric) | -0.58 | 1.58 | 3.43 |
| regression normal | - | - | - |
| regression QR | - | - | 2.15 |
| regression SVD | - | - | 2.67 |

## 5. Does the storage matter? Matrix{Number} vs Matrix{Float64}  (n = 64)

A normal `mat(row, row, ...)` holds `Matrix{Number}`: every entry is a boxed number. `to_mat` holds a plain `Matrix{Float64}`. The package functions accept both, so the same Julia function is timed on both kinds of input.

| operation | Matrix{Number} | Matrix{Float64} | Number / Float64 |
|---|---|---|---|
| A * B | 21.31 ms | 14.38 ms | 1.5x |
| det | 628.7 µs | 133.3 µs | 4.7x |
| inverse | 1.16 ms | 579.3 µs | 2.0x |
| solve LU | 711.6 µs | 717.3 µs | 1.0x |
| LU | 691.1 µs | 187.6 µs | 3.7x |
| QR | 1.68 ms | 1.15 ms | 1.5x |
| SVD | 3.90 ms | 3.13 ms | 1.2x |
