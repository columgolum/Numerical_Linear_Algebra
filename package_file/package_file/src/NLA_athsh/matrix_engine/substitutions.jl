
function augment(A::Matrix{<:Number}, b::AbstractVecOrMat{<:Number})
    # Returns the augmented matrix [A | b] (b becomes the last column(s)), which is the input of solveLSE)
    if size(A, 1) != size(b, 1)
        throw(ArgumentError("A and b must have the same number of rows"))
    end
    return convert(Matrix{Number}, hcat(A, b))
end
     
function back_substitution(R_raw :: AbstractMatrix{<:Number}, c_raw :: AbstractVecOrMat{<:Number})
    #=
    Solves R x = c when R is UPPER triangular (for example the R of a QR decomposition).
    The last equation has only one unknown (x_n), so we solve it first, then put x_n in the second last equation
    which now also has only one unknown, and so on upwards.
    If R has more rows than columns (m x n, m > n) only the first n rows are used, the rows below them are 0 in R.
    =#
    R = Float64.(R_raw)
    c = Float64.(c_raw)[:]       # a column matrix becomes a plain vector
    n = size(R, 2)
    if size(R, 1) < n || length(c) < n
        throw(ArgumentError("R needs at least as many rows as columns, and c at least as many entries as R has columns"))
    end

    tol = _zero_tol(R)           # a diagonal entry smaller than this is treated as 0
    x = zeros(Float64, n, 1)
    for i in n:-1:1
        if abs(R[i, i]) <= tol
            throw(ArgumentError("Zero on the diagonal of R: there is no unique solution"))
        end
        b_comp = c[i]
        for j in i+1:1:n
            b_comp -= R[i, j] * x[j]     # the unknowns below row i are already known
        end
        x[i] = b_comp / R[i, i]
    end
    return x
end

function forward_substitution(L_raw :: AbstractMatrix{<:Number}, b_raw :: AbstractVecOrMat{<:Number})
    #=
    Solves L y = b when L is LOWER triangular (for example the L of an LU decomposition).
    The first equation has only one unknown (y_1), so we solve it first and then go downwards.
    =#
    L = Float64.(L_raw)
    b = Float64.(b_raw)[:]
    n = size(L, 1)
    if size(L, 2) != n || length(b) != n
        throw(ArgumentError("L must be a square matrix and b must have as many entries as L has rows"))
    end

    tol = _zero_tol(L)
    y = zeros(Float64, n, 1)
    for i in 1:1:n
        if abs(L[i, i]) <= tol
            throw(ArgumentError("Zero on the diagonal of L: there is no unique solution"))
        end
        b_comp = b[i]
        for j in 1:1:i-1
            b_comp -= L[i, j] * y[j]         # the unknowns above row i are already known
        end
        y[i] = b_comp / L[i, i]
    end
    return y
end