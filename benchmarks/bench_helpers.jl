# Julia helpers for the benchmark scripts. benchmarks/common.py loads this file with jl.include.
# NLA defines its own det and dot in Main, so this file does NOT say `using LinearAlgebra` (that would clash with them).
# Every LinearAlgebra function below is written with its full name, LinearAlgebra.xxx, so the reference is really
# Julia's own function and never one of NLA's.
import LinearAlgebra

# Best time (in seconds) of f(args...), measured inside Julia, so Python's call overhead is not included.
# The first call compiles the function, so it is run once before the timing starts.
function bench_best_time(f, args...; reps = 3)
    f(args...)
    best = Inf
    for _ in 1:reps
        t0 = time_ns()
        f(args...)
        best = min(best, (time_ns() - t0) / 1.0e9)
    end
    return best
end

# Bytes allocated by one call of f(args...) (everything it allocates, also temporary arrays).
function bench_allocated_bytes(f, args...)
    f(args...)
    return @allocated f(args...)
end

# Julia's own LinearAlgebra: the reference. Each function returns plain matrices, so Python can read them.
la_solve(A, b) = A \ b

function la_lu(A)
    F = LinearAlgebra.lu(A)
    return Matrix(F.L), Matrix(F.U), F.p        # A[F.p, :] = L * U
end

function la_qr(A)
    F = LinearAlgebra.qr(A)
    return Matrix(F.Q), Matrix(F.R)
end

function la_svd(A)
    F = LinearAlgebra.svd(A)
    return F.U, F.S, F.V
end

# Least squares with an intercept, the same job as linear_regression(X, y)
la_lstsq(X, y) = hcat(ones(size(X, 1)), X) \ y
