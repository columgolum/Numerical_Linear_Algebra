from setuptools import setup, find_packages

setup(
    name="NLA_athsh",
    version="0.2.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "juliacall>=0.9.14",
    ],
    extras_require={
        "numpy": ["numpy"],
        "test": ["pytest", "numpy"],
    },
    package_data={
        "": ["*.jl", "*/*.jl", "juliapkg.json"],
    },
    include_package_data=True,
    python_requires=">=3.10",
)
