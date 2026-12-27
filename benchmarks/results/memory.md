# Memory: NumPy vs Julia LinearAlgebra vs NLA



## Environment

- date: 2026-12-27
- machine: Windows-11-10.0.26300-SP0, 16 logical CPUs
- Python 3.13.5, NumPy 2.1.3
- Julia 1.11.9 (1 Julia threads, 8 BLAS threads)

## 1. Storage of one n x n matrix

`Matrix{Number}` is what `mat(row, row, ...)` creates: an array of pointers, and every entry is a separate boxed number. `Matrix{Float64}` (what `to_mat` creates) and NumPy store the numbers side by side, 8 bytes each.

| n | NumPy float64 | Julia Matrix{Float64} | Julia Matrix{Number} | Number / Float64 |
|---|---|---|---|---|
| 32 | 8.19 kB | 8.24 kB | 16.43 kB | 2.0x |
| 64 | 32.77 kB | 32.82 kB | 65.58 kB | 2.0x |
| 128 | 131.07 kB | 131.12 kB | 262.19 kB | 2.0x |
| 256 | 524.29 kB | 524.34 kB | 1.05 MB | 2.0x |

## 2. Bytes allocated by one call (n = 64)

NumPy: peak allocation seen by tracemalloc (a lower bound, see the top of this file). Julia LA and NLA: total bytes allocated by the call, measured by Julia's `@allocated` (temporary arrays included). For reference, one n x n float64 matrix is 32.77 kB.

| operation | NumPy (peak) | Julia LA (allocated) | NLA (allocated) | NLA / Julia LA |
|---|---|---|---|---|
| A * B | 33.32 kB | 32.89 kB | 8.42 MB | 256.1x |
| transpose | 32.96 kB | 32.89 kB | 32.87 kB | 1.0x |
| det | 392 B | 33.49 kB | 101.99 kB | 3.0x |
| inverse | 33.74 kB | 66.37 kB | 203.98 kB | 3.1x |
| solve GE | 1.55 kB | 34.02 kB | 143.89 kB | 4.2x |
| solve LU | 1.55 kB | 34.04 kB | 358.08 kB | 10.5x |
| solve QR | 1.55 kB | 34.02 kB | 5.33 MB | 156.5x |
| ref | - | 33.48 kB | 106.66 kB | 3.2x |
| LU | - | 33.51 kB | 286.71 kB | 8.6x |
| QR | 104.92 kB | 69.99 kB | 5.15 MB | 73.5x |
| SVD | 67.67 kB | 205.43 kB | 10.23 MB | 49.8x |
| eigenvalues (symmetric) | 1.46 kB | 57.52 kB | 220.38 MB | 3831.0x |
| eigenvalues (general) | 9.23 kB | 74.48 kB | JuliaError | - |
| eigenvectors (symmetric) | 34.55 kB | 123.19 kB | 246.95 MB | 2004.7x |
| regression normal | 16.32 kB | 68.67 kB | 43.15 kB | 0.6x |
| regression QR | 16.32 kB | 68.68 kB | 10.81 MB | 157.4x |
| regression SVD | 16.32 kB | 68.62 kB | 10.98 MB | 160.1x |

## 3. Python memory used by the conversions (n = 64)

tracemalloc sees only memory that Python and NumPy allocate. The Julia side (the matrix itself) is not in these numbers.

| conversion | peak Python-side allocation |
|---|---|
| mat(*a.tolist()) | 136.98 kB |
| to_mat(a) | 680 B |
| A.to_numpy()  (a copy) | 632 B |
| A.to_numpy(copy=False)  (a view) | 680 B |
