"""Print the versions of Python and the packages, and compare them with the versions of the paper's run."""
import importlib
import platform
import sys

PAPER = {"python": "3.11", "numpy": "1.26", "pandas": "2.2", "scipy": "1.13", "sklearn": "1.5", "statsmodels": "0.14", "matplotlib": "3.9"}


def main():
    have = {"python": platform.python_version()}
    for m in ("numpy", "pandas", "scipy", "sklearn", "statsmodels", "matplotlib", "openpyxl", "xgboost"):
        try:
            have[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001
            have[m] = "missing"
    diff = [k for k, v in PAPER.items() if not str(have.get(k, "")).startswith(v)]
    print("environment: " + ", ".join(f"{k} {v}" for k, v in have.items()))
    if have["openpyxl"] == "missing":
        print("openpyxl is needed to read the TCGA clinical table (xlsx)")
    if have["xgboost"] == "missing":
        print("xgboost missing: the XGBoost learner falls back to histogram gradient boosting (as in the pipeline)")
    if diff:
        print("differs from the paper's environment in: " + ", ".join(f"{k} (paper {PAPER[k]})" for k in diff))
        return 1
    print("same versions as the paper's run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
