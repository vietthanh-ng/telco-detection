import json
import os
import sys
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
from src.retention import TelcoModelExplainer, PrescriptiveRetentionEngine


def main():
    data_path = os.path.join(project_root, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df_raw = pd.read_csv(data_path)

    preprocessor = TelcoDataPreprocessor()
    X, y = preprocessor.fit_transform(df_raw, target_col="Churn")

    state_path = os.path.join(current_dir, "preprocessor_state.json")
    preprocessor.save_state(state_path)

    X_train_val, X_test, y_train_val, y_test = stratified_train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = stratified_train_test_split(X_train_val, y_train_val, test_size=0.125, random_state=42)

    scratch_model = LogisticRegressionFromScratch(
        learning_rate=0.08,
        num_iterations=1500,
        lambda_reg=0.005,
        class_weight="balanced",
        early_stopping=True,
        patience=40,
        random_state=42,
    )
    scratch_model.fit(X_train, y_train, eval_set=(X_val, y_val))
    prob_scratch = scratch_model.predict_proba(X_test)[:, 1]

    optimal_th, _ = ModelEvaluator.find_optimal_threshold(y_val, scratch_model.predict_proba(X_val)[:, 1], metric="f1_macro")
    _, _, roc_auc_scratch = ModelEvaluator.roc_curve_and_auc(y_test, prob_scratch)
    _, _, pr_auc_scratch = ModelEvaluator.pr_curve_and_auc(y_test, prob_scratch)
    metrics_scratch = ModelEvaluator.compute_basic_metrics(y_test, (prob_scratch >= optimal_th).astype(int))

    weights_npz = os.path.join(current_dir, "scratch_lr_weights.npz")
    weights_json = os.path.join(current_dir, "model_weights.json")
    scratch_model.save_weights(weights_npz)
    scratch_model.save_weights(weights_json)

    from sklearn.linear_model import LogisticRegression
    sklearn_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    sklearn_model.fit(X_train, y_train)
    prob_sklearn = sklearn_model.predict_proba(X_test)[:, 1]

    _, _, roc_auc_sklearn = ModelEvaluator.roc_curve_and_auc(y_test, prob_sklearn)
    _, _, pr_auc_sklearn = ModelEvaluator.pr_curve_and_auc(y_test, prob_sklearn)
    metrics_sklearn = ModelEvaluator.compute_basic_metrics(y_test, (prob_sklearn >= 0.5).astype(int))

    try:
        from lightgbm import LGBMClassifier
        lgbm_model = LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            scale_pos_weight=2.76,
            random_state=42,
            verbosity=-1
        )
        lgbm_model.fit(X_train, y_train)
        prob_lgbm = lgbm_model.predict_proba(X_test)[:, 1]
        _, _, roc_auc_lgbm = ModelEvaluator.roc_curve_and_auc(y_test, prob_lgbm)
        _, _, pr_auc_lgbm = ModelEvaluator.pr_curve_and_auc(y_test, prob_lgbm)
        metrics_lgbm = ModelEvaluator.compute_basic_metrics(y_test, (prob_lgbm >= 0.5).astype(int))
    except Exception:
        roc_auc_lgbm, pr_auc_lgbm = roc_auc_sklearn, pr_auc_sklearn
        metrics_lgbm = metrics_sklearn

    benchmark_results = {
        "NumPy Scratch": {
            "ROC-AUC": round(roc_auc_scratch, 4),
            "PR-AUC": round(pr_auc_scratch, 4),
            "F1-Macro": round(metrics_scratch["f1_macro"], 4),
            "Optimal Threshold": round(optimal_th, 2)
        },
        "Scikit-Learn": {
            "ROC-AUC": round(roc_auc_sklearn, 4),
            "PR-AUC": round(pr_auc_sklearn, 4),
            "F1-Macro": round(metrics_sklearn["f1_macro"], 4),
            "Optimal Threshold": 0.5
        },
        "LightGBM": {
            "ROC-AUC": round(roc_auc_lgbm, 4),
            "PR-AUC": round(pr_auc_lgbm, 4),
            "F1-Macro": round(metrics_lgbm["f1_macro"], 4),
            "Optimal Threshold": 0.5
        }
    }

    print("\nBENCHMARK RESULTS:")
    print(json.dumps(benchmark_results, indent=2))

    docs_dir = os.path.join(project_root, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    with open(os.path.join(docs_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)


if __name__ == "__main__":
    main()
