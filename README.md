# Telco Customer Churn Intelligence & Retention Copilot

An end-to-end machine learning system for predicting telecommunications customer churn, attributing individual risk drivers (Explainable AI), and simulating actionable retention strategies on the **IBM Telco Customer Churn** dataset (**7,043 subscribers**).

**Authors:** Nguyen Viet Thanh, Hoang Trung Kien

---

## 1. Key Capabilities

- **Imbalance-Aware Churn Prediction:** Custom NumPy implementation of $L_2$-regularized, class-weighted Logistic Regression with numerically stable piecewise Sigmoid activation and validation-tuned decision thresholds.
- **Model Benchmarking:** Reproducible side-by-side comparison against Scikit-Learn (`LogisticRegression`, L-BFGS) and LightGBM on an identical stratified 70/10/20 split (`random_state=42`).
- **Explainable AI (XAI):** Transparent per-subscriber feature attribution highlighting top risk catalysts and retention anchors.
- **Interactive What-If Retention Simulator (Streamlit):** Search and filter all 7,043 subscribers, diagnose new customer profiles in real time, simulate contract/discount/support interventions, and review tailored retention scripts.

---

## 2. Benchmark Results

Evaluated on the held-out test set (**1,409 subscribers**, 26.54% churn prevalence), with each model calibrated at its validation-optimal F1-macro threshold:

| Model | Threshold ($\tau^*$) | ROC-AUC | PR-AUC | F1-Macro | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weighted $L_2$ Logistic (NumPy)** | 0.64 | 0.8586 | 0.6988 | 0.7593 | **68.72%** | 62.23% |
| **Scikit-Learn Logistic (L-BFGS)** | 0.67 | **0.8608** | **0.7014** | 0.7602 | 66.84% | **63.45%** |
| **LightGBM Classifier** | 0.63 | 0.8548 | 0.6818 | **0.7620** | 67.65% | 63.41% |

---

## 3. Quick Start (macOS, Linux & Windows)

**Prerequisite:** **Python 3.9+** installed (with internet access on the first run so `run.py` can automatically install any missing packages).

### Step 1: Download the Repository
Click **Code → Download ZIP** and extract it, or clone via Git:
```bash
git clone https://github.com/vietthanh-ng/telco-detection.git
cd telco-detection
```

### Step 2: Run with a Single Command

#### macOS / Linux (Terminal)
```bash
# 1. Launch the interactive Streamlit Dashboard (http://localhost:8501)
python3 run.py

# 2. Generate all 7 benchmark & analysis charts into charts/
python3 run.py charts

# 3. Retrain models and print benchmark metrics
python3 run.py train
```

#### Windows (Command Prompt / PowerShell)
```powershell
# 1. Launch the interactive Streamlit Dashboard (http://localhost:8501)
python run.py

# 2. Generate all 7 benchmark & analysis charts into charts\
python run.py charts

# 3. Retrain models and print benchmark metrics
python run.py train
```

> **Notes:**
> - Press `Ctrl + C` in the terminal to stop the Streamlit server.
> - To pre-install all dependencies at once: `pip install -r requirements.txt`.

---

## 4. Repository Structure

```text
├── app/                     # Interactive Streamlit dashboard
├── charts/                  # Generated evaluation & analysis figures
├── data/                    # IBM Telco Customer Churn dataset (7,043 rows)
├── docs/                    # Technical paper (paper.pdf) and benchmark summary JSON
├── notebooks/               # Exploratory data analysis (EDA) notebook
├── src/                     # Preprocessing, NumPy LR model, training & XAI/retention modules
├── generate_charts.py       # Script to regenerate all charts from real model runs
├── run.py                   # Unified cross-platform launcher (auto-installs missing packages)
└── requirements.txt         # Minimal Python dependency list
```

---

## 5. Technical Paper

- **Full Paper (PDF):** [docs/paper.pdf](docs/paper.pdf)
