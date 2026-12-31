# thetis

Python environment for classification with rejection, conformal prediction, and data quality experiments.

## Requirements

Python **3.10+** (the initial environment is tested with Python 3.10).
The `.python-version` file selects Python 3.10 for tools that support it.

Included: Jupyter, scikit-learn, NumPy, pandas, MAPIE, scikit-fallback,
[PUNCC](https://github.com/deel-ai/puncc), cleanlab, and
[reject by Arthur Thuy](https://github.com/arthur-thuy/reject) (PyPI `reject`).
NumPy is restricted to 1.26.x for compatibility with PUNCC and reject.

## Setup (Linux / macOS / WSL)

```bash
cd thetis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/check_environment.py
python -m jupyterlab
```

If `venv` is unavailable on Ubuntu/WSL, install the matching `python3-venv`
package, or use `uv venv --python 3.10 .venv`.

## Setup (Windows PowerShell)

Create a separate Windows environment; a WSL environment cannot be used by Windows Python.

```powershell
cd thetis
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/check_environment.py
python -m jupyterlab
```

## Reproduce the tested environment

`requirements.txt` specifies the requested packages and compatible version ranges.
`requirements-lock.txt` pins the resolved direct and transitive dependencies tested
on Linux / WSL with Python 3.10:

```bash
python -m pip install -r requirements-lock.txt
```

Resolve dependencies again from `requirements.txt` when targeting other Python
versions or platforms. Compatibility with every newer Python release is not guaranteed.
The virtual environment is local and is not committed to Git.

## Optional named Jupyter kernel

With the environment active:

```bash
python -m ipykernel install --user --name thetis --display-name "Python (thetis)"
```

## Publish to GitHub

If this local repository has not yet been published, authenticate with GitHub CLI
and run from this directory:

```bash
gh auth login
gh repo create thetis --public --source=. --remote=origin --push
```
