"""Verify Python version, requested imports, and a basic scikit-learn fit."""

import importlib
from importlib.metadata import version
import sys


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or newer is required")

    packages = {
        "jupyter": "jupyter_core",
        "ipykernel": "ipykernel",
        "ipython": "IPython",
        "nbformat": "nbformat",
        "nbclient": "nbclient",
        "nbconvert": "nbconvert",
        "scikit-learn": "sklearn",
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "joblib": "joblib",
        "threadpoolctl": "threadpoolctl",
        "matplotlib": "matplotlib",
        "MAPIE": "mapie",
        "scikit-fallback": "skfb",
        "puncc": "deel.puncc",
        "cleanlab": "cleanlab",
        # The package root is empty; exercise the real API and its dependencies.
        "reject": "reject.reject",
        "tabulate": "tabulate",
    }
    print(f"Python {sys.version.split()[0]}")
    for distribution, module in packages.items():
        importlib.import_module(module)
        print(f"{distribution}=={version(distribution)}")

    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    model = LogisticRegression(max_iter=500).fit(X, y)
    assert model.predict(X[:3]).shape == (3,)
    print("All requested imports and scikit-learn smoke test passed.")


if __name__ == "__main__":
    main()
