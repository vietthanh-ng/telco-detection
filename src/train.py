"""Training and benchmarking pipeline (single source of truth for all reported results).

`python src/train.py` retrains the NumPy model, benchmarks it against
Scikit-Learn and LightGBM on the same 70/10/20 stratified split, and writes
docs/benchmark_summary.json. `run_benchmark()` is also imported by
generate_charts.py so that charts and tables always come from the same run.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.preprocessing import TelcoDataPreprocessor, stratified_train_test_split
from src.model import LogisticRegressionFromScratch, ModelEvaluator

# Hyperparameters of the primary model (reported in the papers)
LEARNING_RATE = 0.08
NUM_ITERATIONS = 5000  # upper bound; training normally stops earlier via early stopping
LAMBDA_REG = 0.005
PATIENCE = 40
SEED = 42


def _latency_ms_per_record(predict_fn, X, n_calls=300):
    """Median single-record inference time in milliseconds (one subscriber per call)."""
    rows = [X[i:i + 1] for i in range(min(n_calls, len(X)))]
    predict_fn(rows[0])  # warm-up
    times = []
    for r in rows:
        t0 = time.perf_counter()
        predict_fn(r)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000.0


def _batch_latency_ms_per_record(predict_fn, X, repeats=50):
    """Best-of-`repeats` batch inference time on the whole test set, divided per record."""
    predict_fn(X)  # warm-up
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        best = min(best, time.perf_counter() - t0)
    return best / len(X) * 1000.0


def run_benchmark(save_artifacts=False):
    data_path = os.path.join(project_root, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    df_raw = pd.read_csv(data_path)

    # Split row indices BEFORE fitting the preprocessor to prevent any data leakage
    y_all = df_raw["Churn"].astype(str).str.strip().str.lower().map({"yes": 1, "1": 1, "no": 0, "0": 0}).values.astype(int)
    idx = np.arange(len(y_all))
    idx_tv, idx_test, y_tv, _ = stratified_train_test_split(idx, y_all, test_size=0.2, random_state=SEED)
    idx_train, idx_val, _, _ = stratified_train_test_split(idx_tv, y_tv, test_size=0.125, random_state=SEED)

    preprocessor = TelcoDataPreprocessor()
    X_train, y_train = preprocessor.fit_transform(df_raw.iloc[idx_train], target_col="Churn")
    X_val, y_val = preprocessor.transform(df_raw.iloc[idx_val], target_col="Churn")
    X_test, y_test = preprocessor.transform(df_raw.iloc[idx_test], target_col="Churn")
    if save_artifacts:
        preprocessor.save_state(os.path.join(current_dir, "preprocessor_state.json"))

    scratch = LogisticRegressionFromScratch(
        learning_rate=LEARNING_RATE, num_iterations=NUM_ITERATIONS, lambda_reg=LAMBDA_REG,
        class_weight="balanced", early_stopping=True, patience=PATIENCE, random_state=SEED,
    )
    scratch.fit(X_train, y_train, eval_set=(X_val, y_val))
    if save_artifacts:
        scratch.save_weights(os.path.join(current_dir, "scratch_lr_weights.npz"))
        scratch.save_weights(os.path.join(current_dir, "model_weights.json"))

    from sklearn.linear_model import LogisticRegression
    sk = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED).fit(X_train, y_train)
    models = {
        "NumPy Scratch": (scratch.predict_proba, scratch),
        "Scikit-Learn": (sk.predict_proba, sk),
    }
    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(n_estimators=120, learning_rate=0.05, scale_pos_weight=2.76,
                              random_state=SEED, verbosity=-1).fit(X_train, y_train)
        models["LightGBM"] = (lgbm.predict_proba, lgbm)
    except Exception as exc:  # e.g. missing libomp on macOS
        print(f"LightGBM unavailable ({exc.__class__.__name__}) - skipped")

    results, probs = {}, {}
    for name, (predict_proba, _) in models.items():
        p_val = predict_proba(X_val)[:, 1]
        p_test = predict_proba(X_test)[:, 1]
        thr, _ = ModelEvaluator.find_optimal_threshold(y_val, p_val, metric="f1_macro")
        m = ModelEvaluator.compute_basic_metrics(y_test, (p_test >= thr).astype(int))
        results[name] = {
            "ROC-AUC": round(ModelEvaluator.roc_curve_and_auc(y_test, p_test)[2], 4),
            "PR-AUC": round(ModelEvaluator.pr_curve_and_auc(y_test, p_test)[2], 4),
            "F1-Macro": round(m["f1_macro"], 4),
            "Recall": round(m["recall"], 4),
            "Precision": round(m["precision"], 4),
            "Optimal Threshold": round(thr, 2),
            "TP": int(m["tp"]), "FP": int(m["fp"]), "TN": int(m["tn"]), "FN": int(m["fn"]),
            "Latency ms/record (single)": round(_latency_ms_per_record(predict_proba, X_test), 4),
            "Latency ms/record (batch)": round(_batch_latency_ms_per_record(predict_proba, X_test), 5),
        }
        probs[name] = p_test

    sizes = {"train": len(y_train), "val": len(y_val), "test": len(y_test), "features": int(X_train.shape[1])}
    training = {
        "epochs_run": len(scratch.train_loss_history),
        "best_epoch": int(scratch.best_iteration_),
        "stopped_early": bool(scratch.stopped_early_),
    }
    return {
        "results": results, "probs": probs, "scratch": scratch, "preprocessor": preprocessor,
        "y_test": y_test, "sizes": sizes, "training": training,
        "X_train": X_train, "test_idx": idx_test, "raw_df": df_raw,
    }


def main():
    out = run_benchmark(save_artifacts=True)
    print("\nBENCHMARK RESULTS:")
    print(json.dumps(out["results"], indent=2))
    print("Split sizes:", out["sizes"])
    print("Training:", out["training"])
    docs_dir = os.path.join(project_root, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    with open(os.path.join(docs_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out["results"], f, indent=2)


if __name__ == "__main__":
    main()
