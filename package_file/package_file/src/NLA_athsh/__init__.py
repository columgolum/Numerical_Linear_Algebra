import os
from juliacall import Main as jl

base_dir = os.path.dirname(os.path.abspath(__file__))

engine_path = os.path.join(base_dir, "matrix_engine")
decomp_path = os.path.join(base_dir, "decompositions")

jl.include(os.path.join(base_dir, "vector_engine", "backend2.jl"))
jl.include(os.path.join(engine_path, "backend.jl"))
jl.include(os.path.join(engine_path, "RDIS.jl"))
jl.include(os.path.join(decomp_path, "LU_QR.jl"))
jl.include(os.path.join(decomp_path, "SVD.jl"))
jl.include(os.path.join(base_dir, "eigen", "eigen.jl"))
jl.include(os.path.join(base_dir, "applied_mathematics", "linear_regression.jl"))
jl.include(os.path.join(engine_path, "substitutions.jl"))

from .vector_engine import vec
from .matrix_engine import mat, identity, zeros, to_mat
