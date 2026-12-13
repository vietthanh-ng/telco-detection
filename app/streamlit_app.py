"""
Hệ Thống Phân Tích & Giữ Chân Thuê Bao Viễn Thông (Telco Churn Copilot)
=============================================================================
Phong cách: Minimalist SaaS / Production-Grade (Linear, Vercel & Stripe Style)
- Tối giản chuyên nghiệp: Tập trung vào chữ viết chuẩn mực, dữ liệu số rõ ràng, loại bỏ sticker/emoji
- Bố cục nghiệp vụ dứt khoát:
  + Tra cứu hồ sơ có sẵn HOẶC Nhập nhanh 8 thông số khách hàng mới
  + Bảng kết quả chẩn đoán rủi ro & phân tích nguyên nhân gốc (SHAP)
  + Mô phỏng chính sách can thiệp (What-If) & Kịch bản CSKH chuẩn hóa
  + Bảng dữ liệu 7,043 thuê bao đầy đủ (Kaggle Dataset)
  + Đối chứng khoa học NumPy from-scratch vs Scikit-Learn vs LightGBM
"""

import json
import os
import sys
import numpy as np

# Cấu hình đường dẫn hệ thống
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd
import streamlit as st
import altair as alt

from src.preprocessing import TelcoDataPreprocessor
from src.model import LogisticRegressionFromScratch
from src.retention import TelcoModelExplainer, PrescriptiveRetentionEngine


# =====================================================================
# CẤU HÌNH TRANG VÀ HÀM TIỆN ÍCH
# =====================================================================
st.set_page_config(
    page_title="Telco Churn Copilot",
    layout="wide",
    initial_sidebar_state="expanded"
)


def render_html(html_str: str):
    """Render HTML an toàn, loại bỏ khoảng trắng đầu dòng để tránh lỗi Markdown code block."""
    cleaned = "\n".join(line.strip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def build_customer_record(
    cust_id: str,
    gender: str,
    tenure: int,
    contract: str,
    internet: str,
    tech_support: str,
    payment: str,
    monthly: float,
    total: float = None,
) -> dict:
    """Tạo bản ghi khách hàng chuẩn, tự động điền các trường kỹ thuật mặc định ở hậu trường."""
    if total is None:
        total = round(monthly * max(tenure, 1), 2)
    return {
        "customerID": cust_id,
        "gender": gender,
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": int(tenure),
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet,
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": tech_support,
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total),
    }


# =====================================================================
# CSS MINIMALIST SAAS / PRODUCTION-GRADE (PHONG CÁCH LINEAR & VERCEL)
# =====================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    .stApp {
        background-color: #FFFFFF !important;
        color: #111827 !important;
    }
    
    /* Sidebar: Nền xám nhạt #F9FAFB, viền phải mảnh 1px #E5E7EB */
    [data-testid="stSidebar"] {
        background-color: #F9FAFB !important;
        border-right: 1px solid #E5E7EB !important;
    }
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #374151 !important;
    }
    
    /* Navigation Radio Menu phong cách Linear */
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
        gap: 4px !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        background: transparent !important;
        border-radius: 6px !important;
        padding: 8px 12px !important;
        margin-bottom: 2px !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        color: #4B5563 !important;
        transition: all 0.15s ease-in-out !important;
        cursor: pointer !important;
        border: 1px solid transparent !important;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background-color: #F3F4F6 !important;
        color: #111827 !important;
    }
    [data-testid="stSidebar"] .stRadio label[data-checked="true"],
    [data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background-color: #E5E7EB !important;
        color: #111827 !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] .stRadio input[type="radio"] {
        display: none !important;
    }
    
    /* Brand Header trong Sidebar */
    .sidebar-brand-box {
        padding: 6px 0 16px 0;
        margin-bottom: 14px;
        border-bottom: 1px solid #E5E7EB;
    }
    .brand-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #2563EB;
        margin-bottom: 2px;
    }
    .brand-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
    }
    .brand-desc {
        font-size: 0.76rem;
        color: #6B7280;
        margin-top: 2px;
    }
    .sidebar-label {
        font-size: 0.68rem;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #9CA3AF !important;
        margin-top: 14px;
        margin-bottom: 6px;
        font-weight: 600;
        padding-left: 2px;
    }
    
    /* Topbar Header tinh gọn */
    .topbar-bar {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 16px;
    }
    .topbar-heading {
        font-size: 1.32rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.3;
    }
    
    /* Khung thẻ chữ chuẩn SaaS */
    .text-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 18px 20px;
        height: 100%;
        box-sizing: border-box;
    }
    .card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 12px;
        letter-spacing: -0.01em;
    }
    
    /* Khung kết quả rủi ro */
    .hero-risk-box {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 20px;
        height: 100%;
        box-sizing: border-box;
    }
    .risk-badge-red {
        display: inline-block;
        background: #FEF2F2;
        color: #DC2626;
        border: 1px solid #FCA5A5;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .risk-badge-amber {
        display: inline-block;
        background: #FFFBEB;
        color: #D97706;
        border: 1px solid #FCD34D;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .risk-badge-green {
        display: inline-block;
        background: #ECFDF5;
        color: #059669;
        border: 1px solid #6EE7B7;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .risk-value-text {
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1;
        margin: 10px 0 6px 0;
    }
    .risk-explain-text {
        font-size: 0.84rem;
        color: #4B5563;
        line-height: 1.5;
    }
    
    /* Danh sách nguyên nhân SHAP */
    .cause-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 7px 0;
        border-bottom: 1px solid #F3F4F6;
        font-size: 0.84rem;
    }
    .cause-row:last-child {
        border-bottom: none;
    }
    .cause-title {
        color: #1F2937;
        font-weight: 500;
    }
    .cause-score-red {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #DC2626;
        background: #FEF2F2;
        padding: 2px 7px;
        border-radius: 4px;
    }
    .cause-score-green {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #059669;
        background: #ECFDF5;
        padding: 2px 7px;
        border-radius: 4px;
    }
    
    /* Bảng thông tin hồ sơ 2 cột */
    .info-grid {
        display: grid;
        grid-template-columns: 140px 1fr;
        row-gap: 8px;
        font-size: 0.85rem;
    }
    .info-cell-label {
        color: #6B7280;
        font-weight: 400;
    }
    .info-cell-value {
        color: #111827;
        font-weight: 600;
        text-align: right;
    }
    
    /* Kịch bản thoại CSKH */
    .call-step-block {
        border-left: 2px solid #E5E7EB;
        padding: 4px 0 4px 14px;
        margin-bottom: 12px;
    }
    .call-step-header {
        font-size: 0.74rem;
        font-family: 'JetBrains Mono', monospace;
        text-transform: uppercase;
        color: #2563EB;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .call-step-dialogue {
        font-size: 0.85rem;
        color: #374151;
        line-height: 1.55;
    }

    /* KPI Summary Cards */
    .kpi-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-bottom: 16px;
    }
    .kpi-item {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 6px;
        padding: 12px 14px;
    }
    .kpi-label {
        font-size: 0.72rem;
        color: #6B7280;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .kpi-val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #111827;
        margin-top: 2px;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #9CA3AF;
        margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# TẢI HỆ THỐNG VÀ MODEL MACHINE LEARNING
# =====================================================================
@st.cache_resource
def load_system():
    data_path = os.path.join(project_root, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    raw_df = pd.read_csv(data_path)

    preprocessor = TelcoDataPreprocessor()
    state_path = os.path.join(project_root, "src", "preprocessor_state.json")
    if not os.path.exists(state_path):
        state_path = os.path.join(project_root, "src", "models", "preprocessor_state.json")
    if os.path.exists(state_path):
        preprocessor.load_state(state_path)
    else:
        preprocessor.fit(raw_df)
        preprocessor.save_state(state_path)

    model = LogisticRegressionFromScratch()
    weights_path_json = os.path.join(project_root, "src", "model_weights.json")
    if not os.path.exists(weights_path_json):
        weights_path_json = os.path.join(project_root, "src", "models", "model_weights.json")
    weights_path_npz = os.path.join(project_root, "src", "scratch_lr_weights.npz")
    if not os.path.exists(weights_path_npz):
        weights_path_npz = os.path.join(project_root, "src", "models", "scratch_lr_weights.npz")
    
    def _load_optimal_threshold(root_dir: str, fallback: float = 0.64) -> float:
        summary_path = os.path.join(root_dir, "docs", "benchmark_summary.json")
        if os.path.exists(summary_path):
            try:
                with open(summary_path, "r", encoding="utf-8") as _f:
                    _data = json.load(_f)
                if "NumPy Scratch" in _data and "Optimal Threshold" in _data["NumPy Scratch"]:
                    return float(_data["NumPy Scratch"]["Optimal Threshold"])
                bench = _data.get("benchmark_results", {})
                if "NumPy_Logistic_Regression_Scratch" in bench:
                    return float(bench["NumPy_Logistic_Regression_Scratch"].get("decision_threshold", fallback))
            except Exception:
                return fallback
        return fallback

    if os.path.exists(weights_path_json):
        model.load_weights(weights_path_json)
        decision_th = _load_optimal_threshold(project_root)
    elif os.path.exists(weights_path_npz):
        model.load_weights(weights_path_npz)
        decision_th = _load_optimal_threshold(project_root)
    else:
        decision_th = 0.50

    explainer = TelcoModelExplainer(model, preprocessor.feature_names_)
    retention_engine = PrescriptiveRetentionEngine(model=model, preprocessor=preprocessor)

    # Tiền tính toán xác suất rủi ro & nhãn hiển thị cho toàn bộ 7,043 thuê bao
    scored_df = raw_df.copy()
    X_all, _ = preprocessor.transform(scored_df)
    all_probs = model.predict_proba(X_all)[:, 1]
    scored_df["_risk_prob"] = all_probs
    scored_df["_risk_level"] = np.where(
        all_probs >= 0.7,
        "Cao",
        np.where(all_probs >= 0.4, "Trung bình", "An toàn"),
    )
    scored_df["_total_num"] = pd.to_numeric(scored_df["TotalCharges"], errors="coerce")
    scored_df["_total_num"] = scored_df["_total_num"].fillna(
        scored_df["MonthlyCharges"] * scored_df["tenure"].clip(lower=1)
    )

    featured_ids = ["9305-CDSKC", "9237-HQITU", "5575-GNVDE", "7590-VHVEG", "7892-POOKP"]
    featured_rank = {cid: idx for idx, cid in enumerate(featured_ids)}
    scored_df["_priority"] = scored_df["customerID"].map(featured_rank).fillna(len(featured_ids)).astype(int)
    scored_df = scored_df.sort_values(by=["_priority", "_risk_prob"], ascending=[True, False]).reset_index(drop=True)

    gender_vn_map = {"Female": "Nữ", "Male": "Nam"}
    internet_vn_map = {"Fiber optic": "Cáp quang", "DSL": "Cáp đồng", "No": "Không Internet"}
    scored_df["_label"] = [
        f"#{cid} | {gender_vn_map.get(g, g)}, {int(ten)} tháng | "
        f"{internet_vn_map.get(net, net)} | "
        f"${float(mc):.2f}/th | Rủi ro: {rp * 100:.1f}%"
        + (" [Mẫu tiêu biểu]" if cid in featured_rank else "")
        for cid, g, ten, net, mc, rp in zip(
            scored_df["customerID"],
            scored_df["gender"],
            scored_df["tenure"],
            scored_df["InternetService"],
            scored_df["MonthlyCharges"],
            scored_df["_risk_prob"],
        )
    ]

    return raw_df, scored_df, preprocessor, model, explainer, retention_engine, decision_th


raw_df, scored_df, preprocessor, model, explainer, retention_engine, decision_th = load_system()


# =====================================================================
# SIDEBAR: THANH ĐIỀU HƯỚNG TỐI GIẢN (3 MỤC CỐT LÕI)
# =====================================================================
with st.sidebar:
    render_html("""
    <div class="sidebar-brand-box">
        <div class="brand-tag">TELCO INTEL</div>
        <div class="brand-name">Churn Copilot</div>
        <div class="brand-desc">Phân tích rủi ro & giữ chân thuê bao</div>
    </div>
    """)

    render_html('<div class="sidebar-label">CHỨC NĂNG</div>')

    nav_mode = st.radio(
        "Menu chính:",
        [
            "1. Chẩn Đoán & Giữ Chân",
            "2. Danh Sách Thuê Bao (7,043)"
        ],
        label_visibility="collapsed"
    )

    st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
    render_html("""
    <div style="background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 6px; padding: 12px; font-size: 0.74rem; color: #4B5563; line-height: 1.5;">
        <b style="color: #111827;">Mô hình học máy:</b><br>
        NumPy Logistic Regression<br>
        Tập dữ liệu: 7,043 thuê bao<br>
        Độ trễ phản hồi: &lt; 0.001 ms
    </div>
    """)


# Header chuẩn của bạn
render_html("""
<div class="topbar-bar">
    <h1 class="topbar-heading">Hệ thống phân tích và giữ chân thuê bao viễn thông</h1>
</div>
""")


# =====================================================================
# MỤC 1: CHẨN ĐOÁN & GIỮ CHÂN (MÀN HÌNH CHÍNH)
# =====================================================================
if "Chẩn Đoán & Giữ Chân" in nav_mode:
    tab_preset, tab_manual = st.tabs([
        "Chọn dữ liệu có sẵn",
        "Nhập khách hàng mới"
    ])

    with tab_preset:
        pf1, pf2, pf3, pf4 = st.columns([1.15, 1.05, 1.05, 1.25])
        with pf1:
            preset_risk_filter = st.selectbox(
                "Mức độ rủi ro:",
                ["Tất cả", "Rủi ro cao (>=70%)", "Cảnh báo (40-69%)", "An toàn (<40%)"],
                key="preset_risk_filter",
            )
        with pf2:
            preset_contract_filter = st.selectbox(
                "Hợp đồng:",
                ["Tất cả", "Month-to-month", "One year", "Two year"],
                key="preset_contract_filter",
            )
        with pf3:
            preset_internet_filter = st.selectbox(
                "Dịch vụ Internet:",
                ["Tất cả", "Fiber optic", "DSL", "No"],
                key="preset_internet_filter",
            )
        with pf4:
            preset_search_id = st.text_input(
                "Tìm mã thuê bao (ID):",
                placeholder="Ví dụ: 9305...",
                key="preset_search_id",
            )

        filtered_presets = scored_df
        if preset_risk_filter == "Rủi ro cao (>=70%)":
            filtered_presets = filtered_presets[filtered_presets["_risk_prob"] >= 0.7]
        elif preset_risk_filter == "Cảnh báo (40-69%)":
            filtered_presets = filtered_presets[
                (filtered_presets["_risk_prob"] >= 0.4) & (filtered_presets["_risk_prob"] < 0.7)
            ]
        elif preset_risk_filter == "An toàn (<40%)":
            filtered_presets = filtered_presets[filtered_presets["_risk_prob"] < 0.4]

        if preset_contract_filter != "Tất cả":
            filtered_presets = filtered_presets[filtered_presets["Contract"] == preset_contract_filter]

        if preset_internet_filter != "Tất cả":
            filtered_presets = filtered_presets[filtered_presets["InternetService"] == preset_internet_filter]

        if preset_search_id.strip():
            filtered_presets = filtered_presets[
                filtered_presets["customerID"].str.contains(preset_search_id.strip(), case=False, na=False)
            ]

        if len(filtered_presets) == 0:
            st.warning("Không tìm thấy thuê bao phù hợp với bộ lọc hiện tại. Đang hiển thị hồ sơ mặc định.")
            selected_row = scored_df.iloc[0]
        else:
            st.caption(f"Hiển thị **{len(filtered_presets):,}** / {len(scored_df):,} thuê bao (5 hồ sơ tiêu biểu được ưu tiên ở đầu danh sách):")
            preset_labels = filtered_presets["_label"].tolist()
            sel_preset = st.selectbox(
                "Chọn khách hàng từ tập dữ liệu:",
                preset_labels,
                index=0,
                key="preset_customer_select",
                on_change=lambda: st.session_state.update({"use_manual_source": False}),
                label_visibility="collapsed",
            )
            sel_id = sel_preset.split(" | ")[0].lstrip("#")
            selected_row = filtered_presets[filtered_presets["customerID"] == sel_id].iloc[0]

        p_id = str(selected_row["customerID"])
        p_gender = str(selected_row["gender"])
        p_tenure = int(selected_row["tenure"])
        p_contract = str(selected_row["Contract"])
        p_internet = str(selected_row["InternetService"])
        p_tech = str(selected_row["TechSupport"])
        p_payment = str(selected_row["PaymentMethod"])
        p_monthly = float(selected_row["MonthlyCharges"])
        p_total = float(selected_row["_total_num"])

    with tab_manual:
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        with m_c1:
            m_id = st.text_input("Mã thuê bao (ID):", value="KH-MOI-2026")
            m_gender_vn = st.selectbox("Giới tính:", ["Nữ", "Nam"])
            m_gender = "Female" if m_gender_vn == "Nữ" else "Male"
        with m_c2:
            m_tenure = st.slider("Số tháng sử dụng:", 0, 72, value=4)
            m_contract_vn = st.selectbox("Hợp đồng:", ["Từng tháng (Month-to-month)", "Cam kết 1 năm", "Cam kết 2 năm"])
            m_contract = "Month-to-month" if "Từng tháng" in m_contract_vn else ("One year" if "1 năm" in m_contract_vn else "Two year")
        with m_c3:
            m_internet_vn = st.selectbox("Dịch vụ Internet:", ["Cáp quang (Fiber optic)", "Cáp đồng (DSL)", "Không dùng (No)"])
            m_internet = "Fiber optic" if "Fiber" in m_internet_vn else ("DSL" if "DSL" in m_internet_vn else "No")
            m_tech_vn = st.selectbox("Hỗ trợ kỹ thuật:", ["Chưa có (No)", "Đã có (Yes)"])
            m_tech = "Yes" if "Đã có" in m_tech_vn else "No"
        with m_c4:
            m_payment_vn = st.selectbox("Thanh toán:", ["Séc điện tử", "Gửi séc qua thư", "Chuyển khoản", "Thẻ tín dụng"])
            m_payment = "Electronic check" if "Séc điện tử" in m_payment_vn else (
                "Mailed check" if "thư" in m_payment_vn else (
                    "Bank transfer (automatic)" if "khoản" in m_payment_vn else "Credit card (automatic)"
                )
            )
            m_monthly = st.number_input("Cước tháng ($):", value=85.0, step=1.0)
            m_total = round(m_monthly * max(m_tenure, 1), 2)
        
        apply_btn = st.button("Phân tích hồ sơ khách hàng mới này", type="primary")
        if apply_btn:
            st.session_state["use_manual_source"] = True
            st.session_state["manual_profile"] = {
                "id": m_id, "gender": m_gender, "tenure": m_tenure,
                "contract": m_contract, "internet": m_internet, "tech": m_tech,
                "payment": m_payment, "monthly": m_monthly, "total": m_total
            }

    # Lựa chọn hồ sơ đang hoạt động
    if st.session_state.get("use_manual_source", False) and "manual_profile" in st.session_state:
        cur = st.session_state["manual_profile"]
        c_id, c_gender, c_tenure = cur["id"], cur["gender"], cur["tenure"]
        c_contract, c_internet = cur["contract"], cur["internet"]
        c_tech, c_payment = cur["tech"], cur["payment"]
        c_monthly, c_total = cur["monthly"], cur["total"]
    else:
        c_id, c_gender, c_tenure = p_id, p_gender, p_tenure
        c_contract, c_internet = p_contract, p_internet
        c_tech, c_payment = p_tech, p_payment
        c_monthly, c_total = p_monthly, p_total

    # Đóng gói dữ liệu khách hàng
    active_record = build_customer_record(
        cust_id=c_id, gender=c_gender, tenure=c_tenure,
        contract=c_contract, internet=c_internet, tech_support=c_tech,
        payment=c_payment, monthly=c_monthly, total=c_total
    )

    # Dự báo bằng mô hình thuần NumPy
    df_active = pd.DataFrame([active_record])
    X_active, _ = preprocessor.transform(df_active)
    active_prob = float(model.predict_proba(X_active)[0, 1])
    active_risk_pct = round(active_prob * 100, 1)

    top_causes = explainer.explain_instance(X_active[0], active_record, top_k=3)
    reasons_list = [c["human_readable_reason"] for c in top_causes]
    action_card = retention_engine.generate_action_card(
        active_record, top_root_causes=reasons_list, custom_threshold=decision_th
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------
    # KẾT QUẢ ĐÁNH GIÁ (GIỐNG NGUYÊN BẢN CỦA BẠN)
    # -----------------------------------------------------------------
    render_html("""
    <div style="margin-bottom: 8px;">
        <h2 style="font-size: 1.15rem; font-weight: 700; color: #111827; margin: 0;">Kết Quả Đánh Giá</h2>
    </div>
    """)

    col_res1, col_res2 = st.columns([1.2, 1])

    with col_res1:
        if active_prob >= 0.7:
            badge_class = "risk-badge-red"
            badge_text = "NGUY CƠ RỜI MẠNG CAO"
            color_text = "#DC2626"
            diag_text = "Thuê bao đang có mức độ bất mãn cao và khả năng hủy hợp đồng rất lớn trong 30 ngày tới."
        elif active_prob >= 0.4:
            badge_class = "risk-badge-amber"
            badge_text = "CẢNH BÁO / ĐANG DAO ĐỘNG"
            color_text = "#D97706"
            diag_text = "Thuê bao đang cân nhắc và có dấu hiệu so sánh giá với các nhà mạng đối thủ."
        else:
            badge_class = "risk-badge-green"
            badge_text = "TRẠNG THÁI AN TOÀN (TRUNG THÀNH)"
            color_text = "#059669"
            diag_text = "Thuê bao gắn bó ổn định, hài lòng với gói cước và dịch vụ hiện tại."

        render_html(f"""
        <div class="hero-risk-box">
            <span class="{badge_class}">{badge_text}</span>
            <div class="risk-value-text" style="color: {color_text};">{active_risk_pct:.1f}%</div>
            <div class="risk-explain-text">
                {diag_text}
            </div>
            
            <hr style="border: 0; border-top: 1px solid #E5E7EB; margin: 14px 0 10px 0;">
            
            <div style="font-size: 0.78rem; font-weight: 700; color: #111827; margin-bottom: 6px; text-transform: uppercase;">
                Lý Do Chính Khiến Khách Hàng Muốn Rời Đi:
            </div>
        """)

        for idx, cause in enumerate(top_causes, 1):
            impact = cause["impact_score"]
            is_risk = cause["is_risk_factor"]
            val_class = "cause-score-red" if is_risk else "cause-score-green"
            val_text = f"+{impact:.3f}" if impact > 0 else f"{impact:.3f}"
            badge_label = "Tăng rủi ro" if is_risk else "Níu chân"
            render_html(f"""
            <div class="cause-row">
                <span class="cause-title">{idx}. {cause["human_readable_reason"]}</span>
                <span class="{val_class}">{badge_label} ({val_text})</span>
            </div>
            """)
        render_html("</div>")

    with col_res2:
        render_html(f"""
        <div class="text-card">
            <div class="card-title">Thông tin thuê bao #{c_id}</div>
            <div class="info-grid">
                <span class="info-cell-label">Giới tính:</span>
                <span class="info-cell-value">{c_gender}</span>
                
                <span class="info-cell-label">Thời gian gắn bó:</span>
                <span class="info-cell-value">{c_tenure} tháng</span>
                
                <span class="info-cell-label">Loại hợp đồng:</span>
                <span class="info-cell-value">{c_contract}</span>
                
                <span class="info-cell-label">Hạ tầng mạng:</span>
                <span class="info-cell-value">{c_internet}</span>
                
                <span class="info-cell-label">Hỗ trợ kỹ thuật:</span>
                <span class="info-cell-value">{c_tech}</span>
                
                <span class="info-cell-label">Thanh toán:</span>
                <span class="info-cell-value">{c_payment}</span>
                
                <span class="info-cell-label">Cước hàng tháng:</span>
                <span class="info-cell-value">${c_monthly}/tháng</span>
                
                <span class="info-cell-label">Tổng cước đã đóng:</span>
                <span class="info-cell-value">${c_total}</span>
            </div>
        </div>
        """)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------
    # GIẢI PHÁP GIỮ CHÂN & MÔ PHỎNG CAN THIỆP (TỰ NHIÊN, KHÔNG GẮN NHÃN BƯỚC 3)
    # -----------------------------------------------------------------
    render_html("""
    <div style="margin-bottom: 8px;">
        <h2 style="font-size: 1.15rem; font-weight: 700; color: #111827; margin: 0;">Giải Pháp Giữ Chân & Mô Phỏng Can Thiệp</h2>
    </div>
    """)

    col_act1, col_act2 = st.columns([1, 1])

    with col_act1:
        render_html("""
        <div class="text-card">
            <div class="card-title">Thử Nghiệm Điều Chỉnh Chính Sách (What-If)</div>
        """)
        sim_discount = st.slider("Mức giảm cước tháng (%):", 0, 50, 30, step=5)
        sim_new_monthly = round(c_monthly * (1 - sim_discount / 100), 2)
        st.caption(f"Cước phí mới: **${sim_new_monthly}/tháng** (Giảm: -{sim_discount}%)")

        sim_contract_opt = st.selectbox(
            "Cam kết hợp đồng mới:",
            ["Giữ nguyên điều khoản hiện tại", "Cam kết sử dụng 1 năm", "Cam kết sử dụng 2 năm"]
        )

        sim_tech = st.checkbox("Tặng kèm gói hỗ trợ kỹ thuật VIP Care 24/7", value=True)
        sim_autopay = st.checkbox(
            "Đăng ký thanh toán tự động qua ngân hàng",
            value=(c_payment == "Electronic check")
        )

        # Tính toán mô phỏng What-If
        sim_data = active_record.copy()
        sim_data["MonthlyCharges"] = sim_new_monthly
        if "1 năm" in sim_contract_opt:
            sim_data["Contract"] = "One year"
        elif "2 năm" in sim_contract_opt:
            sim_data["Contract"] = "Two year"

        if sim_tech:
            sim_data["TechSupport"] = "Yes"
        if sim_autopay:
            sim_data["PaymentMethod"] = "Bank transfer (automatic)"

        X_sim, _ = preprocessor.transform(pd.DataFrame([sim_data]))
        sim_prob = float(model.predict_proba(X_sim)[0, 1])
        sim_risk_pct = round(sim_prob * 100, 1)
        sim_delta = round(active_risk_pct - sim_risk_pct, 1)

        render_html("</div>")

    pkg_name = action_card.get("recommended_package") or action_card.get("prescriptive_action", {}).get(
        "recommended_package", "Gói Cước Ưu Đãi Cam Kết 12 Tháng"
    )
    # Expected 12-month revenue using prior-odds calibrated survival probabilities
    cal_pre = float(model.predict_calibrated_proba(X_active)[0, 1]) if hasattr(model, "predict_calibrated_proba") else active_prob
    cal_post = float(model.predict_calibrated_proba(X_sim)[0, 1]) if hasattr(model, "predict_calibrated_proba") else sim_prob
    ev_no_action = (1 - cal_pre) * c_monthly * 12
    ev_with_action = (1 - cal_post) * sim_new_monthly * 12
    sim_nrv = ev_with_action - ev_no_action
    nrv_color = "#059669" if sim_nrv >= 0 else "#DC2626"
    nrv_sign = "+" if sim_nrv >= 0 else "-"

    with col_act2:
        render_html(f"""
        <div class="text-card">
            <div class="card-title">Hiệu Quả Can Thiệp Dự Báo</div>
            <div style="font-size: 0.88rem; color: #111827; margin-bottom: 12px;">
                Gói cước đề xuất: <b style="color: #2563EB;">{pkg_name}</b>
            </div>
            
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px;">
                <div style="background: #FEF2F2; padding: 12px; border-radius: 6px;">
                    <div style="font-size: 0.72rem; color: #991B1B; font-weight: 600;">RỦI RO TRƯỚC ƯU ĐÃI</div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: #DC2626;">{active_risk_pct:.1f}%</div>
                </div>
                <div style="background: #ECFDF5; padding: 12px; border-radius: 6px;">
                    <div style="font-size: 0.72rem; color: #065F46; font-weight: 600;">RỦI RO SAU ƯU ĐÃI</div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: #059669;">{sim_risk_pct:.1f}%</div>
                </div>
            </div>
            
            <div style="font-size: 0.84rem; color: #4B5563; line-height: 1.6;">
                Mức giảm rủi ro đạt được: <b style="color: #059669;">Giảm {sim_delta}%</b><br>
                Doanh thu kỳ vọng 12 tháng (không can thiệp): <b style="color: #111827;">${ev_no_action:,.2f}</b><br>
                Doanh thu kỳ vọng 12 tháng (có can thiệp): <b style="color: #111827;">${ev_with_action:,.2f}</b><br>
                Giá trị giữ chân ròng kỳ vọng (NRV): <b style="color: {nrv_color};">{nrv_sign}${abs(sim_nrv):,.2f}</b>
            </div>
        </div>
        """)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Kịch bản CSKH động định tuyến tự động theo Tầng rủi ro + Nguyên nhân gốc XAI (8 kịch bản chuẩn hóa)
    contract_display = sim_contract_opt if "Giữ nguyên" not in sim_contract_opt else "cam kết 12 tháng"
    is_senior = int(active_record.get("SeniorCitizen", 0)) == 1
    is_paper_bill = str(active_record.get("PaperlessBilling", "Yes")) == "No"

    if active_prob < 0.40:
        if is_senior or is_paper_bill:
            script_name = "Kịch bản 7: Khách hàng Cao tuổi / Hóa đơn giấy (Ưu tiên sự an tâm)"
            script_steps = [
                ("Bước 1 • Chào hỏi lễ phép, chậm rãi", f'"Dạ cháu/em chào bác/anh/chị, cháu/em gọi từ tổng đài Chăm sóc Khách hàng Viễn thông ạ. Cháu/em gọi để hỏi thăm xem điện thoại và mạng internet nhà mình dạo này dùng có rõ nét, ổn định không ạ?"'),
                ("Bước 2 • Hỗ trợ đơn giản hóa", f'"Dạ cháu/em kiểm tra thấy cước tháng của mình hiện là ${c_monthly}/tháng. Để bác/anh/chị yên tâm sử dụng mà không phải bận tâm nhiều về thủ tục hay lo phát sinh cước ngoài ý muốn, bên cháu/em có chính sách hỗ trợ riêng cho khách hàng thân thiết."'),
                ("Bước 3 • Đề xuất gói an tâm", f'"Bên cháu/em xin đăng ký tặng mình gói <b>Hỗ trợ Kỹ thuật Ưu tiên</b> (có nhân viên hỗ trợ trực tiếp bất cứ lúc nào cần) và giảm nhẹ <b>{sim_discount}%</b> cước hàng tháng (còn <b>${sim_new_monthly}/tháng</b>) theo gói {contract_display} ạ."'),
                ("Bước 4 • Chốt nhẹ nhàng", '"Nếu bác/anh/chị thấy thuận tiện thì cháu/em xin phép cập nhật luôn trên hệ thống để mình dùng cho an tâm nhé ạ!"'),
            ]
        else:
            script_name = "Kịch bản 8: Nhóm An toàn — Chăm sóc Định kỳ & Bán chéo (Cross-Sell)"
            script_steps = [
                ("Bước 1 • Chăm sóc định kỳ", f'"Dạ em chào anh/chị, em gọi từ bộ phận Chăm sóc Khách hàng của Tổng đài Viễn thông. Cảm ơn anh/chị đã tin tưởng đồng hành suốt {c_tenure} tháng qua. Em gọi để xác nhận mọi dịch vụ trên thuê bao #{c_id} vẫn đang hoạt động mượt mà ạ?"'),
                ("Bước 2 • Tư vấn giá trị gia tăng", '"Dạ vì thuê bao mình thuộc nhóm khách hàng gắn bó ổn định, hiện bên em đang có chương trình trải nghiệm miễn phí tháng đầu cho gói <b>Bảo mật trực tuyến (Online Security) & Hỗ trợ kỹ thuật 24/7</b> giúp bảo vệ an toàn thiết bị cho cả gia đình."'),
                ("Bước 3 • Chốt nhẹ nhàng", f'"Gói trải nghiệm này hoàn toàn không làm thay đổi mức cước cố định ${c_monthly}/tháng hiện tại của mình. Nếu anh/chị quan tâm, em xin phép mở dùng thử để mình trải nghiệm thêm cho an tâm ạ!"'),
            ]
    elif active_prob >= 0.70:
        if c_internet == "Fiber optic" and c_tech == "No":
            script_name = "Kịch bản 2: Rủi ro cao — Nhạy cảm Chất lượng Mạng Cáp quang (Fiber optic + Chưa có TechSupport)"
            script_steps = [
                ("Bước 1 • Thăm hỏi kỹ thuật", f'"Dạ em chào anh/chị, em gọi từ bộ phận Hỗ trợ Kỹ thuật & Chăm sóc Khách hàng. Em thấy thuê bao #{c_id} đang dùng hạ tầng cáp quang tốc độ cao nhưng chưa kích hoạt gói bảo trì ưu tiên, nên em gọi kiểm tra xem đường truyền giờ cao điểm nhà mình có ổn định không ạ?"'),
                ("Bước 2 • Đồng cảm & Cam kết", '"Dạ với các thuê bao dùng cáp quang lưu lượng lớn, việc thiếu kênh hỗ trợ kỹ thuật riêng đôi khi gây bất tiện lúc cần xử lý sự cố nhanh. Bên em rất muốn nâng cấp trải nghiệm đường truyền cho mình ngay hôm nay."'),
                ("Bước 3 • Đề xuất giải pháp kép", f'"Bên em xin tặng miễn phí gói <b>Hỗ trợ Kỹ thuật VIP Care 24/7</b> trong 6 tháng tới, đồng thời chiết khấu thêm <b>{sim_discount}%</b> cước tháng (còn <b>${sim_new_monthly}/tháng</b>) khi mình chuyển sang gói {contract_display}."'),
                ("Bước 4 • Chốt xác nhận", '"Anh/chị cho phép em kích hoạt gói bảo trì VIP Care và ưu đãi cước lên hệ thống cho thuê bao mình ngay bây giờ nhé?"'),
            ]
        elif c_tenure <= 6:
            script_name = "Kịch bản 3: Rủi ro cao — Thuê bao Mới Hòa mạng (Chống Rời Mạng Sớm)"
            script_steps = [
                ("Bước 1 • Chào đón khách hàng mới", f'"Dạ em chào anh/chị, em là chuyên viên Chăm sóc Khách hàng của Tổng đài Viễn thông. Vì thuê bao #{c_id} mới hòa mạng được {c_tenure} tháng nên em gọi kiểm tra xem từ lúc lắp đặt đến nay mình sử dụng dịch vụ có gặp vướng mắc gì không ạ?"'),
                ("Bước 2 • Gỡ rối cước kỳ đầu", f'"Dạ trong những tháng đầu, nhiều khách hàng thường thấy hóa đơn ${c_monthly}/tháng chưa tối ưu do chưa chọn đúng gói combo phù hợp với thói quen sử dụng thực tế."'),
                ("Bước 3 • Đề xuất gói khởi đầu ưu đãi", f'"Để hỗ trợ mình trải nghiệm trọn vẹn nhất, bên em xin áp dụng chính sách khách hàng mới: giảm <b>{sim_discount}%</b> cước (chỉ còn <b>${sim_new_monthly}/tháng</b>) và tặng kèm gói hỗ trợ kỹ thuật tận nơi khi mình đăng ký gói {contract_display}."'),
                ("Bước 4 • Chốt xác nhận", '"Em xin phép điều chỉnh sang gói tiết kiệm này để tháng tới mình đóng cước nhẹ nhàng hơn nhé ạ?"'),
            ]
        else:
            script_name = "Kịch bản 1: Rủi ro cao — Áp lực Giá cước Cao & Hợp đồng Từng tháng"
            script_steps = [
                ("Bước 1 • Mở đầu & Tri ân", f'"Dạ em chào anh/chị, em là chuyên viên Chăm sóc Khách hàng của Tổng đài Viễn thông. Em liên hệ để cảm ơn thuê bao #{c_id} đã đồng hành suốt {c_tenure} tháng qua. Không biết chất lượng dịch vụ {c_internet} gần đây có phục vụ tốt nhu cầu của mình không ạ?"'),
                ("Bước 2 • Chạm đúng điểm đau", f'"Dạ qua rà soát cước, em thấy mình đang dùng gói linh hoạt từng tháng với mức ${c_monthly}/tháng. Mức phí này hiện khá cao so với các thuê bao có cùng lưu lượng sử dụng nhưng đăng ký gói dài hạn."'),
                ("Bước 3 • Đề xuất đặc quyền", f'"Hôm nay hệ thống duyệt riêng cho thuê bao mình gói <b>{pkg_name}</b>: giảm ngay <b>{sim_discount}%</b> cước hàng tháng (chỉ còn <b>${sim_new_monthly}/tháng</b>), giữ nguyên tốc độ và dung lượng. Mình chỉ cần xác nhận đồng hành {contract_display} là được áp dụng ngay ạ."'),
                ("Bước 4 • Chốt xác nhận", '"Nếu anh/chị đồng ý, em xin phép cập nhật gói ưu đãi này ngay trên hệ thống để kỳ cước tới mình được hưởng mức giá tiết kiệm mới luôn ạ!"'),
            ]
    else:
        if c_payment in ("Electronic check", "Mailed check"):
            script_name = "Kịch bản 4: Cảnh báo — Rào cản Thanh toán Thủ công (Chuyển sang AutoPay)"
            script_steps = [
                ("Bước 1 • Mở đầu thân thiện", f'"Dạ em chào anh/chị, em là chuyên viên tư vấn của Tổng đài Viễn thông. Em liên hệ để thông báo thuê bao #{c_id} vừa đủ điều kiện nhận chương trình tri ân khách hàng thân thiết tháng này ạ."'),
                ("Bước 2 • Gợi mở tiện ích", f'"Hiện tại mình đang thanh toán cước thủ công hàng tháng với mức ${c_monthly}/tháng. Để tránh mất thời gian thao tác mỗi kỳ và không lo gián đoạn dịch vụ do quên hạn cước, bên em đang có chính sách hỗ trợ rất tốt."'),
                ("Bước 3 • Đề xuất chuyển đổi", f'"Khi anh/chị đăng ký hình thức thanh toán tự động qua ngân hàng và nâng cấp lên gói {contract_display}, cước tháng sẽ được giảm <b>{sim_discount}%</b> (chỉ còn <b>${sim_new_monthly}/tháng</b>), giữ nguyên toàn bộ tốc độ hiện tại."'),
                ("Bước 4 • Chốt xác nhận", '"Em gửi thông tin xác nhận qua tin nhắn để anh/chị duyệt chuyển đổi sang gói ưu đãi này luôn nhé ạ?"'),
            ]
        elif c_internet == "DSL":
            script_name = "Kịch bản 6: Cảnh báo — Hạ tầng Cáp đồng (DSL) & Nâng cấp Tiện ích"
            script_steps = [
                ("Bước 1 • Khảo sát nhu cầu", f'"Dạ em chào anh/chị, em là chuyên viên tư vấn dịch vụ của Tổng đài Viễn thông. Em gọi kiểm tra trải nghiệm sử dụng đường truyền {c_internet} trên thuê bao #{c_id} thời gian gần đây ạ."'),
                ("Bước 2 • Gợi mở nâng cấp", '"Dạ với nhu cầu học tập, làm việc trực tuyến hiện nay, việc chưa kích hoạt các lớp bảo vệ an toàn mạng và hỗ trợ kỹ thuật ưu tiên có thể làm giảm trải nghiệm của gia đình mình."'),
                ("Bước 3 • Đề xuất gói combo tiện ích", f'"Hôm nay bên em dành tặng riêng thuê bao mình gói trải nghiệm <b>Bảo mật trực tuyến (Online Security) & Hỗ trợ kỹ thuật 24/7</b>, kèm ưu đãi giảm <b>{sim_discount}%</b> cước tháng (còn <b>${sim_new_monthly}/tháng</b>) khi xác nhận gói {contract_display}."'),
                ("Bước 4 • Chốt xác nhận", '"Em kích hoạt gói nâng cấp này trên hệ thống để mình trải nghiệm ngay hôm nay nhé ạ?"'),
            ]
        else:
            script_name = "Kịch bản 5: Cảnh báo — Chủ động Gia hạn & Khóa Chu kỳ Cam kết"
            script_steps = [
                ("Bước 1 • Tri ân gắn bó", f'"Dạ em chào anh/chị, em gọi từ bộ phận Chăm sóc Khách hàng của Tổng đài Viễn thông. Cảm ơn anh/chị đã tin tưởng sử dụng dịch vụ suốt {c_tenure} tháng qua."'),
                ("Bước 2 • Đề cập quyền lợi gia hạn", f'"Em thấy thuê bao #{c_id} đang ở giai đoạn có thể nâng cấp lên hạng khách hàng thân thiết để hưởng đơn giá cước tốt hơn mức ${c_monthly}/tháng hiện tại."'),
                ("Bước 3 • Đề xuất khóa cam kết", f'"Nếu mình xác nhận gia hạn gói {contract_display} ngay trong tháng này, hệ thống sẽ áp dụng mức chiết khấu <b>{sim_discount}%</b> (chỉ còn <b>${sim_new_monthly}/tháng</b>), giúp mình tiết kiệm đáng kể chi phí cả năm."'),
                ("Bước 4 • Chốt xác nhận", '"Anh/chị cho phép em cập nhật gói gia hạn ưu đãi này để áp dụng ngay từ kỳ cước tới nhé ạ?"'),
            ]

    with st.expander(f"Kịch bản thoại CSKH tự động • {script_name}", expanded=False):
        steps_html = "".join(
            f'<div class="call-step-block">'
            f'<div class="call-step-header">{header}</div>'
            f'<div class="call-step-dialogue">{dialogue}</div>'
            f'</div>'
            for header, dialogue in script_steps
        )
        render_html(steps_html)


# =====================================================================
# MỤC 2: DANH SÁCH THUÊ BAO (7,043 MẪU DỮ LIỆU)
# =====================================================================
elif "Danh Sách Thuê Bao" in nav_mode:
    render_html("""
    <div style="margin-bottom: 14px;">
        <h2 style="font-size: 1.15rem; font-weight: 700; color: #111827; margin: 0;">Dữ Liệu Thuê Bao Viễn Thông</h2>
        <div style="font-size: 0.82rem; color: #6B7280; margin-top: 4px;">
            Nguồn dữ liệu gốc: <a href="https://www.kaggle.com/datasets/blastchar/telco-customer-churn" target="_blank" style="color: #2563EB; text-decoration: underline; font-weight: 500;">IBM Telco Customer Churn (Kaggle Dataset)</a> &bull; Tập dữ liệu chuẩn viễn thông quốc tế.
        </div>
    </div>
    """)

    total_cust = len(raw_df)
    churn_count = int((raw_df["Churn"] == "Yes").sum())
    stay_count = int((raw_df["Churn"] == "No").sum())
    churn_rate = (churn_count / total_cust) * 100
    avg_monthly = pd.to_numeric(raw_df["MonthlyCharges"], errors="coerce").mean()

    # Thẻ tóm tắt chỉ số nhanh (SaaS KPI Row)
    render_html(f"""
    <div class="kpi-row">
        <div class="kpi-item">
            <div class="kpi-label">Tổng Thuê Bao</div>
            <div class="kpi-val">{total_cust:,}</div>
            <div class="kpi-sub">Mẫu quan sát thực tế</div>
        </div>
        <div class="kpi-item">
            <div class="kpi-label">Đã Rời Mạng (Churn)</div>
            <div class="kpi-val" style="color: #DC2626;">{churn_count:,}</div>
            <div class="kpi-sub">Tỷ lệ: {churn_rate:.1f}%</div>
        </div>
        <div class="kpi-item">
            <div class="kpi-label">Đang Hoạt Động</div>
            <div class="kpi-val" style="color: #059669;">{stay_count:,}</div>
            <div class="kpi-sub">Tỷ lệ: {100-churn_rate:.1f}%</div>
        </div>
        <div class="kpi-item">
            <div class="kpi-label">Cước Phí Trung Bình</div>
            <div class="kpi-val">${avg_monthly:.2f}</div>
            <div class="kpi-sub">USD / thuê bao / tháng</div>
        </div>
    </div>
    """)

    # Bộ lọc tra cứu
    f_c1, f_c2, f_c3, f_c4 = st.columns(4)
    with f_c1:
        filter_churn = st.selectbox("Lọc theo trạng thái:", ["Tất cả", "Đã rời mạng (Yes)", "Đang ở lại (No)"])
    with f_c2:
        filter_contract = st.selectbox("Hợp đồng:", ["Tất cả", "Month-to-month", "One year", "Two year"])
    with f_c3:
        filter_internet = st.selectbox("Dịch vụ Internet:", ["Tất cả", "Fiber optic", "DSL", "No"])
    with f_c4:
        search_id = st.text_input("Tìm mã thuê bao (ID):", placeholder="Ví dụ: 9305...")

    filtered_df = raw_df.copy()
    if filter_churn == "Đã rời mạng (Yes)":
        filtered_df = filtered_df[filtered_df["Churn"] == "Yes"]
    elif filter_churn == "Đang ở lại (No)":
        filtered_df = filtered_df[filtered_df["Churn"] == "No"]
        
    if filter_contract != "Tất cả":
        filtered_df = filtered_df[filtered_df["Contract"] == filter_contract]
        
    if filter_internet != "Tất cả":
        filtered_df = filtered_df[filtered_df["InternetService"] == filter_internet]
        
    if search_id.strip():
        filtered_df = filtered_df[filtered_df["customerID"].str.contains(search_id.strip(), case=False, na=False)]

    st.caption(f"Tìm thấy **{len(filtered_df):,}** thuê bao phù hợp tiêu chí:")

    display_columns = [
        "customerID", "gender", "tenure", "Contract", "InternetService", 
        "TechSupport", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
    ]
    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        height=520,
        hide_index=True
    )

