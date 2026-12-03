"""
Generate all project charts from REAL data and REAL model outputs.

Run:  python generate_charts.py      (or double-click run_charts.sh / run_charts.bat)
Output: PNG files in the ./charts folder.

Nothing here is hard-coded: every curve and number is computed from the dataset
with the same split (70/10/20, seed 42) and model settings as src/train.py.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.model import LogisticRegressionFromScratch, ModelEvaluator  # noqa: E402
from src.preprocessing import TelcoDataPreprocessor, stratified_train_test_split  # noqa: E402

OUT_DIR = os.path.join(ROOT, "charts")
os.makedirs(OUT_DIR, exist_ok=True)

# Soft, light palette
BLUE, RED, GREEN, GREY = "#7fa8d6", "#e8908a", "#8fc9a6", "#a9b0b8"
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#cccccc",
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
})


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved charts/{name}")


def main():
    print("Loading data and training models (a few seconds)...")
    df = pd.read_csv(os.path.join(ROOT, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv"))

    prep = TelcoDataPreprocessor()
    X, y = prep.fit_transform(df, target_col="Churn")
    X_tv, X_te, y_tv, y_te = stratified_train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr, X_va, y_tr, y_va = stratified_train_test_split(X_tv, y_tv, test_size=0.125, random_state=42)

    scratch = LogisticRegressionFromScratch(
        learning_rate=0.08, num_iterations=1500, lambda_reg=0.005,
        class_weight="balanced", early_stopping=True, patience=40, random_state=42,
    )
    scratch.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    p_scratch = scratch.predict_proba(X_te)[:, 1]
    p_scratch_val = scratch.predict_proba(X_va)[:, 1]
    thr, _ = ModelEvaluator.find_optimal_threshold(y_va, p_scratch_val, metric="f1_macro")

    from sklearn.linear_model import LogisticRegression
    sk = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr, y_tr)
    p_sk = sk.predict_proba(X_te)[:, 1]

    models = [("NumPy Scratch", p_scratch, BLUE, "-"), ("Scikit-Learn", p_sk, RED, "--")]
    try:
        from lightgbm import LGBMClassifier
        lgb = LGBMClassifier(n_estimators=120, learning_rate=0.05, scale_pos_weight=2.76,
                             random_state=42, verbosity=-1).fit(X_tr, y_tr)
        models.append(("LightGBM", lgb.predict_proba(X_te)[:, 1], GREEN, ":"))
    except Exception:
        print("  (LightGBM not available - skipped)")

    print("\nGenerating charts:")

    # 1. Label distribution + churn by contract (from the raw CSV)
    churn = df["Churn"].value_counts()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].pie([churn["No"], churn["Yes"]], labels=[f"Stay\n{churn['No']:,}", f"Churn\n{churn['Yes']:,}"],
              colors=[BLUE, RED], autopct="%1.1f%%", startangle=90,
              wedgeprops=dict(width=0.45, edgecolor="white"))
    ax[0].set_title(f"Label distribution (N = {len(df):,})")
    rate = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    rate = rate.reindex(["Month-to-month", "One year", "Two year"])
    bars = ax[1].bar(rate.index, rate.values, color=[RED, "#f0c48a", GREEN], width=0.55)
    for b, v in zip(bars, rate.values):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")
    ax[1].set_ylabel("Churn rate (%)")
    ax[1].set_title("Churn rate by contract type")
    save(fig, "chart_01_eda_label_contract.png")

    # 2. Loss convergence
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(scratch.train_loss_history, color=BLUE, lw=2, label="Train loss")
    ax.plot(scratch.val_loss_history, color=RED, lw=2, ls="--", label="Validation loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Weighted BCE + L2 loss")
    ax.set_title("Loss convergence (early stopping)")
    ax.legend()
    save(fig, "chart_02_loss_convergence.png")

    # 3. ROC + PR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p, c, ls in models:
        fpr, tpr, auc = ModelEvaluator.roc_curve_and_auc(y_te, p)
        rec, prec, pra = ModelEvaluator.pr_curve_and_auc(y_te, p)
        ax[0].plot(fpr, tpr, color=c, ls=ls, lw=2, label=f"{name} (AUC = {auc:.4f})")
        ax[1].plot(rec[1:], prec[1:], color=c, ls=ls, lw=2, label=f"{name} (PR-AUC = {pra:.4f})")
        print(f"    {name}: ROC-AUC = {auc:.4f}, PR-AUC = {pra:.4f}")
    ax[0].plot([0, 1], [0, 1], color=GREY, ls="-.", lw=1, label="Random")
    ax[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y_te.mean(), color=GREY, ls="-.", lw=1, label=f"Baseline ({y_te.mean():.1%})")
    ax[1].set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].legend(loc="upper right", fontsize=8)
    save(fig, "chart_03_roc_pr_curves.png")

    # 4. Confusion matrices
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.8))
    axes = np.atleast_1d(axes)
    for a, (name, p, _, _) in zip(axes, models):
        t = thr if name == "NumPy Scratch" else 0.5
        cm = ModelEvaluator.confusion_matrix(y_te, (p >= t).astype(int))
        a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.4)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13, fontweight="bold")
        a.set_xticks([0, 1], ["Stay", "Churn"])
        a.set_yticks([0, 1], ["Stay", "Churn"])
        a.set_xlabel("Predicted")
        a.set_ylabel("Actual")
        a.set_title(f"{name} (threshold {t:.2f})", fontsize=10)
    save(fig, "chart_04_confusion_matrices.png")

    # 5. Feature importance (scratch model weights)
    w = pd.Series(scratch.weights, index=prep.feature_names_)
    top = w.reindex(w.abs().sort_values(ascending=False).head(12).index)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top.index, top.values, color=[RED if v > 0 else BLUE for v in top.values])
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("Weight (red: raises churn risk, blue: lowers it)")
    ax.set_title("Top 12 features (NumPy Scratch model)")
    save(fig, "chart_05_feature_importance.png")

    # 6. Metric comparison
    rows = []
    for name, p, _, _ in models:
        t = thr if name == "NumPy Scratch" else 0.5
        m = ModelEvaluator.compute_basic_metrics(y_te, (p >= t).astype(int))
        rows.append((name, ModelEvaluator.roc_curve_and_auc(y_te, p)[2],
                     ModelEvaluator.pr_curve_and_auc(y_te, p)[2], m["f1_macro"]))
    labels = ["ROC-AUC", "PR-AUC", "F1-Macro"]
    x = np.arange(len(labels))
    wd = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, ((name, *vals), (_, _, c, _)) in enumerate(zip(rows, models)):
        bars = ax.bar(x + k * wd - 0.4 + wd / 2, vals, wd, label=name, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on the test set")
    ax.legend(loc="lower right")
    save(fig, "chart_06_model_comparison.png")

    print(f"\nDone. Open the folder: {OUT_DIR}")


if __name__ == "__main__":
    main()
