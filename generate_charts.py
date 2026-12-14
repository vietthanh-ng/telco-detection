"""
Generate all project charts from REAL data and REAL model outputs.

Run:   python generate_charts.py              (English, saved to ./charts)
       python generate_charts.py --lang vi    (Vietnamese labels)
       python generate_charts.py --lang en --out some/folder

Every curve, matrix and number is computed by src/train.py:run_benchmark()
(70/10/20 stratified split, seed 42) - nothing is hard-coded.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.model import ModelEvaluator  # noqa: E402
from src.retention import PrescriptiveRetentionEngine  # noqa: E402
from src.train import run_benchmark  # noqa: E402

BLUE, RED, GREEN, GREY, ORANGE = "#7fa8d6", "#e8908a", "#8fc9a6", "#a9b0b8", "#f0c48a"
DISPLAY = {
    "NumPy Scratch": "Weighted L2 Logistic (NumPy)",
    "Scikit-Learn": "Scikit-Learn (L-BFGS)",
    "LightGBM": "LightGBM Classifier",
}
COLORS = {"NumPy Scratch": BLUE, "Scikit-Learn": RED, "LightGBM": GREEN}
STYLES = {"NumPy Scratch": "-", "Scikit-Learn": "--", "LightGBM": ":"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#cccccc",
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
})

T = {
    "en": {
        "stay": "Stay", "churn": "Churn", "label_dist": "Label distribution (N = {n:,})",
        "by_contract": "Churn rate by contract type", "churn_rate": "Churn rate (%)",
        "contracts": ["Month-to-month", "One year", "Two year"],
        "loss_title": "Loss convergence", "iter": "Epoch", "loss_y": "Weighted BCE + L2 loss",
        "train_loss": "Training loss", "val_loss": "Validation loss",
        "best_ckpt": "Best validation checkpoint (epoch {e})",
        "roc_title": "ROC curve", "fpr": "False positive rate", "tpr": "True positive rate (recall)",
        "random": "Random", "pr_title": "Precision-Recall curve", "recall": "Recall",
        "precision": "Precision", "baseline": "Baseline prevalence ({p:.1%})",
        "cm_title": "{m} (threshold {t:.2f})", "pred": "Predicted", "actual": "Actual",
        "feat_title": "Top 12 features (standardized 1-SD log-odds impact)",
        "feat_x": "Standardized impact $w_j \\cdot \\sigma_j$ (red: raises churn risk, blue: lowers)",
        "cmp_title": "Model comparison on the test set",
        "cf_title": "Counterfactual risk simulation", "cf_y": "Predicted churn probability (%)",
        "cf_pre": "Before\n(month-to-month, ${a:.2f}/mo)", "cf_post": "After\n(12-month plan, ${b:.2f}/mo)",
        "cf_reduction": "Risk reduction:\n-{d:.1f} pts",
        "fin_title": "Expected 12-month value (retention-weighted)", "fin_y": "Expected value (USD)",
        "fin_cats": ["Expected rev.\n(no action)", "Expected rev.\n(with action)", "Expected\nNRV gain"],
    },
    "vi": {
        "stay": "Ở lại", "churn": "Rời mạng", "label_dist": "Phân bố nhãn (N = {n:,})",
        "by_contract": "Tỷ lệ rời mạng theo loại hợp đồng", "churn_rate": "Tỷ lệ rời mạng (%)",
        "contracts": ["Từng tháng", "Cam kết 1 năm", "Cam kết 2 năm"],
        "loss_title": "Hội tụ hàm mất mát", "iter": "Vòng lặp", "loss_y": "BCE có trọng số + L2",
        "train_loss": "Mất mát huấn luyện", "val_loss": "Mất mát kiểm định",
        "best_ckpt": "Điểm kiểm định tốt nhất (vòng {e})",
        "roc_title": "Đường cong ROC", "fpr": "Tỷ lệ dương tính giả", "tpr": "Tỷ lệ dương tính thật (độ nhạy)",
        "random": "Ngẫu nhiên", "pr_title": "Đường cong Precision-Recall", "recall": "Độ nhạy (Recall)",
        "precision": "Độ chính xác (Precision)", "baseline": "Tỷ lệ nền ({p:.1%})",
        "cm_title": "{m} (ngưỡng {t:.2f})", "pred": "Dự đoán", "actual": "Thực tế",
        "feat_title": "12 đặc trưng quan trọng nhất (tác động chuẩn hóa 1-SD)",
        "feat_x": "Tác động chuẩn hóa $w_j \\cdot \\sigma_j$ (đỏ: tăng rủi ro, xanh: giảm)",
        "cmp_title": "So sánh các mô hình trên tập kiểm tra",
        "cf_title": "Mô phỏng phản thực tế về rủi ro", "cf_y": "Xác suất rời mạng dự đoán (%)",
        "cf_pre": "Trước\n(hợp đồng tháng, ${a:.2f}/tháng)", "cf_post": "Sau\n(gói 12 tháng, ${b:.2f}/tháng)",
        "cf_reduction": "Giảm rủi ro:\n-{d:.1f} điểm %",
        "fin_title": "Giá trị kỳ vọng 12 tháng (có xét xác suất ở lại)", "fin_y": "Giá trị kỳ vọng (USD)",
        "fin_cats": ["Doanh thu kỳ vọng\n(không can thiệp)", "Doanh thu kỳ vọng\n(có can thiệp)", "Lợi ích ròng\nkỳ vọng (NRV)"],
    },
}

# Illustrative high-risk subscriber used for the counterfactual simulation
PROTOTYPE = {
    "customerID": "CUST-8839", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.50, "TotalCharges": 5 * 89.50,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "vi"], default="en")
    ap.add_argument("--out", default=os.path.join(ROOT, "charts"))
    ap.add_argument("--prefix", default="chart_", help="file name prefix")
    args = ap.parse_args()
    t = T[args.lang]
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading data and training models (a few seconds)...")
    bench = run_benchmark()
    res, probs, scratch = bench["results"], bench["probs"], bench["scratch"]
    prep, y_te = bench["preprocessor"], bench["y_test"]
    df = pd.read_csv(os.path.join(ROOT, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    names = list(res.keys())

    def save(fig, name):
        fig.savefig(os.path.join(out_dir, name), dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {name}")

    print("\nGenerating charts:")

    # 1. EDA
    churn = df["Churn"].value_counts()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].pie([churn["No"], churn["Yes"]],
              labels=[f"{t['stay']}\n{churn['No']:,}", f"{t['churn']}\n{churn['Yes']:,}"],
              colors=[BLUE, RED], autopct="%1.1f%%", startangle=90,
              wedgeprops=dict(width=0.45, edgecolor="white"))
    ax[0].set_title(t["label_dist"].format(n=len(df)))
    rate = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    rate = rate.reindex(["Month-to-month", "One year", "Two year"])
    bars = ax[1].bar(t["contracts"], rate.values, color=[RED, ORANGE, GREEN], width=0.55)
    for b, v in zip(bars, rate.values):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")
    ax[1].set_ylabel(t["churn_rate"])
    ax[1].set_title(t["by_contract"])
    save(fig, f"{args.prefix}01_eda_label_contract.png")

    # 2. Loss convergence
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(scratch.train_loss_history, color=BLUE, lw=2, label=t["train_loss"])
    ax.plot(scratch.val_loss_history, color=RED, lw=2, ls="--", label=t["val_loss"])
    best = int(bench["training"]["best_epoch"]) or (int(np.argmin(scratch.val_loss_history)) + 1)
    ax.axvline(best, color=GREY, ls=":", lw=1.2, label=t["best_ckpt"].format(e=best))
    ax.set_xlabel(t["iter"])
    ax.set_ylabel(t["loss_y"])
    ax.set_title(t["loss_title"])
    ax.legend()
    save(fig, f"{args.prefix}02_loss_convergence.png")

    # 3. ROC + PR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for n in names:
        fpr, tpr, auc = ModelEvaluator.roc_curve_and_auc(y_te, probs[n])
        rec, prec, pra = ModelEvaluator.pr_curve_and_auc(y_te, probs[n])
        lbl = DISPLAY.get(n, n)
        ax[0].plot(fpr, tpr, color=COLORS[n], ls=STYLES[n], lw=2, label=f"{lbl} (AUC = {auc:.4f})")
        ax[1].plot(rec[1:], prec[1:], color=COLORS[n], ls=STYLES[n], lw=2, label=f"{lbl} (PR-AUC = {pra:.4f})")
    ax[0].plot([0, 1], [0, 1], color=GREY, ls="-.", lw=1, label=t["random"])
    ax[0].set(title=t["roc_title"], xlabel=t["fpr"], ylabel=t["tpr"])
    ax[1].axhline(y_te.mean(), color=GREY, ls="-.", lw=1, label=t["baseline"].format(p=y_te.mean()))
    ax[1].set(title=t["pr_title"], xlabel=t["recall"], ylabel=t["precision"])
    ax[0].legend(loc="lower right", fontsize=8, framealpha=0.92)
    ax[1].set_ylim(0.0, 1.05)
    ax[1].legend(loc="lower left", bbox_to_anchor=(0.04, 0.28), fontsize=8, framealpha=0.92)
    save(fig, f"{args.prefix}03_roc_pr_curves.png")

    # 4. Confusion matrices (each model at its own validation-optimal threshold)
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.8))
    axes = np.atleast_1d(axes)
    for a, n in zip(axes, names):
        r = res[n]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.4)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13, fontweight="bold")
        a.set_xticks([0, 1], [t["stay"], t["churn"]])
        a.set_yticks([0, 1], [t["stay"], t["churn"]])
        a.set_xlabel(t["pred"])
        a.set_ylabel(t["actual"])
        a.set_title(t["cm_title"].format(m=DISPLAY.get(n, n), t=r["Optimal Threshold"]), fontsize=9.5)
    save(fig, f"{args.prefix}04_confusion_matrices.png")

    # 5. Feature importance (standardized 1-SD log-odds impact: w_j * std_j on training set)
    w = pd.Series(scratch.weights, index=prep.feature_names_)
    stds = pd.Series(np.std(bench["X_train"], axis=0), index=prep.feature_names_)
    std_impact = w * stds
    top = std_impact.reindex(std_impact.abs().sort_values(ascending=False).head(12).index)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top.index, top.values, color=[RED if v > 0 else BLUE for v in top.values])
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel(t["feat_x"])
    ax.set_title(t["feat_title"])
    save(fig, f"{args.prefix}05_feature_importance.png")

    # 6. Model comparison
    labels = ["ROC-AUC", "PR-AUC", "F1-Macro"]
    x = np.arange(len(labels))
    wd = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, n in enumerate(names):
        vals = [res[n][m] for m in labels]
        bars = ax.bar(x + k * wd - 0.4 + wd / 2, vals, wd, label=DISPLAY.get(n, n), color=COLORS[n])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_title(t["cmp_title"])
    ax.legend(loc="lower right")
    save(fig, f"{args.prefix}06_model_comparison.png")

    # 7. Counterfactual simulation (real retention engine on the prototype subscriber + test cohort summary)
    engine = PrescriptiveRetentionEngine(scratch, prep)
    card = engine.generate_action_card(PROTOTYPE)
    cf = card["counterfactual_simulation"]
    fin = card["financial_impact"]

    # Population-level effect on the held-out test set for subscribers flagged >= tau*
    p_test = probs["NumPy Scratch"]
    flagged_local = np.where(p_test >= res["NumPy Scratch"]["Optimal Threshold"])[0]
    flagged_rows = bench["raw_df"].iloc[bench["test_idx"][flagged_local]].to_dict("records")
    flagged_y = y_te[flagged_local]
    before, after, ev0_list, ev1_list, nrv_list, disc_cost_list = [], [], [], [], [], []
    for rec in flagged_rows:
        c = engine.generate_action_card(rec)
        s = c["counterfactual_simulation"]
        fi = c["financial_impact"]
        before.append(s["before_risk_pct"])
        after.append(s["after_risk_pct"])
        ev0_list.append(fi["expected_revenue_no_action_12m"])
        ev1_list.append(fi["expected_revenue_with_action_12m"])
        nrv_list.append(fi["net_retention_value_12m"])
        disc_cost_list.append(fi["monthly_charge_saved"] * 12.0)
    before, after = np.array(before), np.array(after)
    nrv_arr = np.array(nrv_list)
    disc_arr = np.array(disc_cost_list)
    fp_mask = (flagged_y == 0)
    tp_mask = (flagged_y == 1)

    # Financial sensitivity across acceptance rate rho and fixed operational cost C_ops
    sensitivity = []
    for rho in (1.0, 0.5, 0.3):
        for c_ops in (0.0, 20.0, 50.0):
            # Only accepting customers receive the offer; operational cost applies per accepted offer
            net_per_flagged = rho * (nrv_arr - c_ops)
            sensitivity.append({
                "acceptance_rate": rho,
                "c_ops": c_ops,
                "mean_nrv": round(float(net_per_flagged.mean()), 2),
                "total_nrv": round(float(net_per_flagged.sum()), 2),
            })

    population = {
        "n_test_flagged": int(len(flagged_rows)),
        "n_tp": int(tp_mask.sum()),
        "n_fp": int(fp_mask.sum()),
        "mean_before_cal_pct": round(float(before.mean()), 1),
        "mean_after_cal_pct": round(float(after.mean()), 1),
        "mean_reduction_pts": round(float((before - after).mean()), 1),
        "mean_ev_no_action": round(float(np.mean(ev0_list)), 2),
        "mean_ev_with_action": round(float(np.mean(ev1_list)), 2),
        "mean_expected_nrv": round(float(nrv_arr.mean()), 2),
        "total_expected_nrv": round(float(nrv_arr.sum()), 2),
        "share_positive_nrv": round(float((nrv_arr > 0).mean()), 3),
        "fp_mean_discount_12m": round(float(disc_arr[fp_mask].mean()), 2),
        "fp_total_cannibalization_12m": round(float(disc_arr[fp_mask].sum()), 2),
        "sensitivity": sensitivity,
    }
    print("  test-cohort calibrated effect:", {k: v for k, v in population.items() if k != "sensitivity"})

    old_arpu = PROTOTYPE["MonthlyCharges"]
    new_arpu = round(old_arpu * 0.70, 2)
    ev0 = fin["expected_revenue_no_action_12m"]
    ev1 = fin["expected_revenue_with_action_12m"]
    nrv = fin["net_retention_value_12m"]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    bars = ax[0].bar([t["cf_pre"].format(a=old_arpu), t["cf_post"].format(b=new_arpu)],
                     [cf["before_risk_pct"], cf["after_risk_pct"]], color=[RED, GREEN], width=0.5)
    for b, v in zip(bars, [cf["before_risk_pct"], cf["after_risk_pct"]]):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
    ax[0].set_ylim(0, 100)
    ax[0].set_ylabel(t["cf_y"])
    ax[0].set_title(t["cf_title"])
    ax[0].text(0.5, 0.78, t["cf_reduction"].format(d=cf["risk_reduction_pct"]), ha="center",
               transform=ax[0].transAxes, fontweight="bold")
    vals = [ev0, ev1, nrv]
    bars = ax[1].bar(t["fin_cats"], vals, color=[GREY, BLUE, GREEN], width=0.55)
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 12, f"${v:,.2f}", ha="center", fontweight="bold")
    ax[1].set_ylim(0, max(vals) * 1.18)
    ax[1].set_ylabel(t["fin_y"])
    ax[1].set_title(t["fin_title"])
    save(fig, f"{args.prefix}07_counterfactual_simulation.png")

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"benchmark": res, "sizes": bench["sizes"], "training": bench["training"],
                   "raw_weights": {k: round(float(v), 3) for k, v in w.reindex(w.abs().sort_values(ascending=False).index).items()},
                   "standardized_impact": {k: round(float(v), 3) for k, v in std_impact.reindex(std_impact.abs().sort_values(ascending=False).index).items()},
                   "population_effect_test": population,
                   "counterfactual": {**cf, "new_charge": new_arpu, "ev_no_action": ev0, "ev_with_action": ev1,
                                      "expected_nrv": nrv, "actions": card["prescribed_actions"]}},
                  f, indent=2, ensure_ascii=False)
    print(f"\nDone. Charts saved in: {out_dir}")
    for n in names:
        print(f"  {n}: ROC-AUC {res[n]['ROC-AUC']}, PR-AUC {res[n]['PR-AUC']}, F1-macro {res[n]['F1-Macro']}")


if __name__ == "__main__":
    main()
