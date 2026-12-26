from juliacall import Main as jl
from ..vector_engine import vec

def identity(n):
    return mat(jl.Identity_matrix(n))

def zeros(m, n):
    return mat(jl.zero_matrix( m, n))

def to_numpy(self, copy=True):
        import numpy as np
        A = self.iter()
        if copy:                          # a fresh copy: Julia makes it, NumPy looks at it without copying again
            return np.asarray(jl.broadcast(jl.Float64, A))
        if not jl.isa(A, jl.Matrix[jl.Float64]):
            raise ValueError("copy=False needs a mat that holds a Float64 matrix (from_array makes one). "
                             "This mat holds Number entries, use copy=True")
        return np.asarray(A)              # a view: NumPy and this mat use the same memory

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        a = self.to_numpy(copy=(copy is not False))     # copy=False gives a view, or a ValueError
        if dtype is not None and np.dtype(dtype) != a.dtype:
            if copy is False:
                raise ValueError("changing the dtype needs a copy")
            a = a.astype(dtype)
        return a
    
class mat ():
    def __init__(self, *rv): # rv = row vectors
        # If Julia gives exactly one matrix/column vector, then it converts it to a matrix
        if len(rv) == 1 and "juliacall" in str(type(rv[0])):
            self.__rv = jl.convert(jl.Matrix[jl.Number], rv[0])
            
        # if multiple items are pass by julia then it horizontally concatenates them and then transposes the result to get a matrix
        else:
            self.__rv = jl.convert(jl.Matrix[jl.Number], jl.transpose(jl.hcat(*rv)))
        
    def iter(self):
        return self.__rv  

    def to_numpy(self, copy=True):
        import numpy as np
        A = self.iter()
        if copy:                          # a fresh copy: Julia makes it, NumPy looks at it without copying again
            return np.asarray(jl.broadcast(jl.Float64, A))
        if not jl.isa(A, jl.Matrix[jl.Float64]):
            raise ValueError("copy=False needs a mat that holds a Float64 matrix (from_array makes one). "
                             "This mat holds Number entries, use copy=True")
        return np.asarray(A)              # a view: NumPy and this mat use the same memory

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        a = self.to_numpy(copy=(copy is not False))     # copy=False gives a view, or a ValueError
        if dtype is not None and np.dtype(dtype) != a.dtype:
            if copy is False:
                raise ValueError("changing the dtype needs a copy")
            a = a.astype(dtype)
        return a
        
    def __repr__(self):
        # Leveraging Julia's own function 
        return jl.sprint(jl.show, jl.MIME("text/plain"), self.__rv)
        
    def dim(self) :
        return jl.size(self.iter())
        
    def transpose(self):
       return mat(jl.transpose_(self.iter()))
    
    def __mul__(u,v):
        if isinstance(v, mat):            # A * B : matrix product
            return mat(jl.matmult(u.iter(),v.iter()))
        return u.scale(v)                 # A * 3

    def __rmul__(u, s):                   # 3 * A
        return u.scale(s)

    ''' in julia matrix multiplication
    first column is build first ( using the 3rd loop { k is changing fastest})
    then using 2nd loo the column is updated again and again ( cuz j changes)
    then i changes and we move to the next column ( then above 2 steps are repeated)'''
    def __add__(u,v):
        return mat((jl.add(u.iter(),v.iter())))
        
    def __sub__(u,v):
        return mat((jl.sub(u.iter(),v.iter())))

    def __getitem__(self, idx):
        i, j = idx
        rows, cols = self.dim()[0], self.dim()[1]
        if not (0 <= i < rows and 0 <= j < cols):
            raise IndexError("Matrix index out of range")
        return self.iter()[i, j]

    def __neg__(u):                      
        return u.scale(-1)

    def __truediv__(u, s):               
        if isinstance(s, mat):           
            return NotImplemented
        return u.scale(1 / s)

    def __len__(self):                    
        return self.dim()[0]

    def __setitem__(self, idx, x):        
        i, j = idx
        rows, cols = self.dim()[0], self.dim()[1]
        if not (0 <= i < rows and 0 <= j < cols):
            raise IndexError("Matrix index out of range")
        self.iter()[i, j] = x

    def col(self, j):
        rows, cols = self.dim()[0], self.dim()[1]
        if not (0 <= j < cols):
            raise IndexError("Column index out of range")
        A = self.iter()
        return mat(*[A[i, j] for i in range(rows)])  

    def row(self, i):
        rows, cols = self.dim()[0], self.dim()[1]
        if not (0 <= i < rows):
            raise IndexError("Row index out of range")
        A = self.iter()
        return mat([A[i, j] for j in range(cols)])   
        
    def trace(u):
        return jl.trace(u.iter())
        
    def ref(u):
       output,rank,nullity = jl.ref(u.iter())
       return mat(output),rank,nullity
        
    def rref(u):
        output,rank,nullity = jl.rref(u.iter())
        return mat(output),rank,nullity
        
    def solveLSE(self, mode):
        result = jl.solveLSE(self.iter(),jl.String(mode))
        if len(result) == 1:
            return "No solution exists"
        elif len(result) == 2:
            
            status, sol = result
            return status, mat(sol)
        else:
            status, part_sol, basis_vecs = result
            return status, mat(part_sol), [mat(v) for v in basis_vecs]

    def inverse(u):
        out = jl.inverse(u.iter())
        # Julia returns the message "Inverse Do Not Exist" (a string) for singular matrices
        if isinstance(out, str) or jl.isa(out, jl.AbstractString):
            return str(out)
        return mat(out)
        
    def det(u):
        return jl.det(u.iter())
        
    def LU(u):
        P,L,U,rank = jl.LU(u.iter())
        return mat(P), mat(L), mat(U), rank
        
    def QR(u):
        Q,R = jl.QR(u.iter())
        return mat(Q), mat(R)
        
    def eigenvalues(u):
        return jl.eigenvalues(u.iter())
        
    def eigenvectors(u):
        return [mat(v) for v in jl.eigenvectors(u.iter())]
        
    def eigen(u):
        eigenvalues, eigenvectors = jl.eigenvalues(u.iter()), jl.eigenvectors(u.iter())
        return [mat(v) for v in eigenvectors], eigenvalues
        
    def scale(u, s):
        return mat(jl.scale(u.iter(), s))
        
    def augment(u, b):
        # [A | b] : b (a column mat) is added as the last column
        return mat(jl.augment(u.iter(), b.iter()))
        
    def solve(u, b, mode="QR"): # if the matrix is not augmented then use this 
        # solves A x = b, same output as solveLSE
        return u.augment(b).solveLSE(mode)
        
    def back_substitution(R, c):
        # solves R x = c for an upper triangular R
        return mat(jl.back_substitution(R.iter(), c.iter()))
        
    def forward_substitution(L, b):
        # solves L y = b for a lower triangular L
        return mat(jl.forward_substitution(L.iter(), b.iter()))
        
    def SVD(u):
        U, Sigma, V, rank = jl.SVD(u.iter())
        return mat(U), mat(Sigma), mat(V), rank
        
    def linear_regression(X, y, mode="QR", intercept=True):
        return mat(jl.linear_regression(X.iter(), y.iter(), mode=jl.String(mode), intercept=jl.Bool(intercept)))
        
    def predict(X, b, intercept=True):
        return mat(jl.predict_linear(X.iter(), b.iter(), intercept=jl.Bool(intercept)))
        
    def pseudo_inv(self):
        return mat(jl.pseudo_inv(self.iter()))

    def rank(self):
        return self.SVD()[3]
        
        

        
        
