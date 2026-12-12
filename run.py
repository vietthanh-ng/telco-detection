"""
Single cross-platform entry point for the Telco Customer Churn & Retention System.

Usage:
    python run.py           # Launch Streamlit Web Dashboard (default)
    python run.py app       # Launch Streamlit Web Dashboard
    python run.py charts    # Generate all 7 charts into ./charts
    python run.py train     # Train & benchmark models (updates docs/benchmark_summary.json)
    python run.py api       # Launch FastAPI REST server (http://localhost:8000/docs)

Missing Python dependencies for the selected command are installed automatically.
"""
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# Map: (import_name, pip_package_name)
DEPS = {
    "app": [("numpy", "numpy"), ("pandas", "pandas"), ("altair", "altair"), ("streamlit", "streamlit")],
    "charts": [("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib")],
    "train": [("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn")],
    "api": [("numpy", "numpy"), ("pandas", "pandas"), ("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("pydantic", "pydantic")],
}


def ensure_packages(cmd: str) -> None:
    missing = [pkg for mod, pkg in DEPS[cmd] if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"[setup] Installing missing packages for '{cmd}': {', '.join(missing)} ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return

    cmd = args[0].lower() if args else "app"
    extra = args[1:]
    if cmd not in DEPS:
        print(f"Unknown command: '{cmd}'. Valid commands: app, charts, train, api")
        print("Run `python run.py --help` for usage.")
        sys.exit(1)

    os.chdir(ROOT)
    ensure_packages(cmd)

    if cmd == "app":
        print("Starting Streamlit Dashboard at http://localhost:8501 ...")
        subprocess.check_call([
            sys.executable, "-m", "streamlit", "run",
            os.path.join(ROOT, "app", "streamlit_app.py"),
            "--server.port", "8501",
            *extra,
        ])
    elif cmd == "charts":
        subprocess.check_call([sys.executable, os.path.join(ROOT, "generate_charts.py"), *extra])
    elif cmd == "train":
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "train.py"), *extra])
    elif cmd == "api":
        print("Starting FastAPI Server at http://localhost:8000/docs ...")
        subprocess.check_call([
            sys.executable, "-m", "uvicorn", "api.main:app",
            "--reload", "--port", "8000",
            *extra,
        ])


if __name__ == "__main__":
    main()
