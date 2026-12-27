# Installation guide

How to install `NLA_athsh`, check that it works, and fix the usual problems. The functions are explained in [FUNCTIONS.md](FUNCTIONS.md).

## What you need

* **Python 3.10 or newer.**
* **Julia** (tested with 1.11). Step 1 below installs it. If no Julia is found on your computer, `juliacall` also tries to download one the first time you import the package (this needs internet), but installing it yourself is more reliable.
* **NumPy** is optional. It is needed only for `to_mat`, `to_numpy`, and for running the tests and benchmarks.

## Install

**1. Install Julia** (skip this if `julia --version` already works)

Windows (Command Prompt or PowerShell):

```
winget install julia -s msstore
```

Linux / macOS:

```
curl -fsSL https://install.julialang.org | sh
```

Both install `juliaup`, the official Julia installer and version manager. **Close the terminal and open a new one**, then check:

```
julia --version
```

It should print a version number (for example `julia version 1.11.x`). Other ways to install Julia are on <https://julialang.org/downloads/>.

Use a virtual environment for the Python part, so that the package does not mix with other projects.

**2. Get the code**

```
git clone https://github.com/columgolum/Numerical_Linear_Algebra.git
cd Numerical_Linear_Algebra
```

**3. Make and activate a virtual environment**

Windows (Command Prompt):

```
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```
python3 -m venv .venv
source .venv/bin/activate
```

**4. Install the package**

```
cd package_file/package_file
pip install -e .
```

`-e` (editable) means that changes in the code are used straight away, without installing again. Use `pip install .` for a normal install.

Extras:

| Command | Adds |
| :--- | :--- |
| `pip install -e ".[numpy]"` | NumPy (for `to_mat` and `to_numpy`) |
| `pip install -e ".[test]"` | NumPy and pytest (to run the tests) |

**Without cloning** (installs the package only, not the tests):

```
pip install "git+https://github.com/columgolum/Numerical_Linear_Algebra.git#subdirectory=package_file/package_file"
```

## Check that it works

```
python -c "from NLA_athsh import mat; print(mat([1, 2], [3, 4]))"
```

It should print a 2 x 2 matrix. **The first run is slow** (a minute or more is possible): Julia sets up its packages and compiles the code. Later runs are much faster.

## Run the tests

From the repository root (the folder that contains `tests/`):

```
pip install -e "package_file/package_file[test]"
pytest tests
```

Expected result: **282 passed, 7 xfailed** (about a minute). The 7 "xfailed" are known gaps that are marked on purpose (`A @ B`, `A == B`, and the overflow of `mag()` at 1e200). To see why each one is marked, run `pytest tests -rx`.

## Run the benchmarks (optional)

```
python benchmarks/run_all.py --quick
```

This writes tables into `benchmarks/results/`. Without `--quick` it takes longer and uses more sizes.

## Common problems

| Problem | What to do |
| :--- | :--- |
| The first `import NLA_athsh` takes a long time | Normal. Julia compiles the code once. Wait for it to finish. |
| `ModuleNotFoundError: No module named 'NLA_athsh'` | The virtual environment is not active, or you installed in another one. Activate `.venv` and run `pip install -e .` again in `package_file/package_file`. |
| `ImportError` mentioning NumPy | You called `to_mat` or `to_numpy` without NumPy. Run `pip install numpy`. |
| `pytest: command not found` | Run `pip install -e ".[test]"` (or `pip install pytest numpy`). |
| Julia cannot be found or downloaded | Install Julia (step 1) and make sure `julia --version` works in a **new** terminal. Without internet `juliacall` cannot download Julia. |
| A path with spaces gives errors on Windows | Put the path in quotes, for example `cd "C:\Users\my name\project"`. |

## Uninstall

```
pip uninstall NLA_athsh
```
