from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


class TelcoModelExplainer:
    def __init__(self, model: Any, feature_names: Any):
        self.model = model
        if hasattr(feature_names, "feature_names_"):
            self.feature_names = list(feature_names.feature_names_)
        elif hasattr(feature_names, "feature_names"):
            self.feature_names = list(feature_names.feature_names)
        else:
            self.feature_names = list(feature_names)
        self.shap_explainer = None
        self._init_explainer()

    def _init_explainer(self):
        try:
            import shap
            if hasattr(self.model, "booster_") or hasattr(self.model, "tree_"):
                self.shap_explainer = shap.TreeExplainer(self.model)
        except Exception:
            self.shap_explainer = None

    def explain_instance(
        self,
        X_single: np.ndarray,
        raw_customer_dict: Optional[Dict[str, Any]] = None,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        X_arr = np.asarray(X_single, dtype=np.float64).reshape(1, -1)

        if self.shap_explainer is not None:
            try:
                shap_vals = self.shap_explainer.shap_values(X_arr)
                if isinstance(shap_vals, list) and len(shap_vals) > 1:
                    contributions = np.array(shap_vals[1][0])
                else:
                    contributions = np.array(shap_vals[0])
            except Exception:
                contributions = self._compute_linear_attribution(X_arr)
        else:
            contributions = self._compute_linear_attribution(X_arr)

        feature_impacts = []
        for name, impact, val in zip(self.feature_names, contributions, X_arr[0]):
            human_readable = self._to_human_readable_reason(name, val, raw_customer_dict)
            feature_impacts.append({
                "feature": name,
                "impact_score": float(impact),
                "is_risk_factor": bool(impact > 0),
                "human_readable_reason": human_readable
            })

        positive_impacts = [f for f in feature_impacts if f["impact_score"] > 0]
        positive_impacts.sort(key=lambda x: x["impact_score"], reverse=True)
        
        if positive_impacts:
            return positive_impacts[:top_k]
        else:
            feature_impacts.sort(key=lambda x: abs(x["impact_score"]), reverse=True)
            return feature_impacts[:top_k]

    def _compute_linear_attribution(self, X_arr: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "weights") and self.model.weights is not None:
            weights = self.model.weights
        elif hasattr(self.model, "coef_"):
            weights = self.model.coef_[0]
        else:
            return np.ones(X_arr.shape[1]) * 0.1
        return weights * X_arr[0]

    @staticmethod
    def _to_human_readable_reason(
        feature_name: str,
        scaled_val: float,
        raw_dict: Optional[Dict[str, Any]] = None
    ) -> str:
        translations = {
            "Contract_One year": "Hợp đồng 1 năm",
            "Contract_Two year": "Hợp đồng 2 năm dài hạn",
            "InternetService_Fiber optic": "Đang dùng cáp quang Fiber Optic (tỷ lệ phàn nàn/cước cao)",
            "InternetService_No": "Không dùng dịch vụ Internet",
            "PaymentMethod_Electronic check": "Thanh toán bằng Electronic check (dễ chậm/hủy cước)",
            "OnlineSecurity_Yes": "Có dịch vụ bảo mật Online Security",
            "TechSupport_Yes": "Có dịch vụ hỗ trợ kỹ thuật Tech Support",
            "PaperlessBilling_Yes": "Sử dụng hóa đơn điện tử",
        }

        if feature_name in translations:
            return translations[feature_name]

        if feature_name == "tenure":
            tenure_val = raw_dict.get("tenure", 0) if raw_dict else int(round(scaled_val))
            if tenure_val <= 6:
                return f"Thuê bao mới gia nhập mạng ({tenure_val} tháng - độ gắn kết chưa cao)"
            return f"Thời gian sử dụng: {tenure_val} tháng"

        if feature_name == "MonthlyCharges":
            monthly_val = raw_dict.get("MonthlyCharges", 0.0) if raw_dict else float(scaled_val)
            if monthly_val > 70.0:
                return f"Cước phí hàng tháng cao (${monthly_val}/tháng)"
            return f"Cước hàng tháng: ${monthly_val}"

        return f"Yếu tố: {feature_name.replace('_', ' ')}"


class PrescriptiveRetentionEngine:
    def __init__(self, model: Any, preprocessor: Any):
        self.model = model
        self.preprocessor = preprocessor
        
        self.catalog = {
            "loyalty_saver_12m": {
                "name": "Gói Cước Ưu Đãi Cam Kết 12 Tháng (12-Month Loyalty Saver Bundle)",
                "target_monthly_charge_discount": 0.35,
                "data_per_day": "4GB tốc độ cao/ngày",
                "voice_benefit": "Miễn phí toàn bộ cuộc gọi nội mạng < 20 phút",
                "suggested_contract": "One year",
                "description": "Chuyển sang gói cước trả sau tiết kiệm, tối ưu chi phí cho thuê bao dùng nhiều data.",
            },
            "vip_care": {
                "name": "Chăm sóc Kỹ thuật Ưu tiên VIP Care",
                "tech_support": "Yes",
                "device_protection": "Yes",
                "duration": "Miễn phí 06 tháng đầu",
                "description": "Kỹ thuật viên hỗ trợ tận nơi trong vòng 2h, bảo dưỡng định kỳ đường truyền Internet.",
            },
            "loyalty_autopay": {
                "name": "Chiết khấu Khách hàng Thân thiết & Thanh toán Tự động",
                "payment_method": "Credit card (automatic)",
                "cashback": "Hoàn tiền 5% cước mỗi tháng khi cài đặt thanh toán tự động",
                "description": "Tích điểm khách hàng thân thiết, đổi voucher dịch vụ và quà tặng tri ân.",
            }
        }

    def generate_action_card(
        self,
        customer_data: Dict[str, Any],
        top_root_causes: Optional[List[str]] = None,
        custom_threshold: float = 0.5
    ) -> Dict[str, Any]:
        df_current = pd.DataFrame([customer_data])
        X_current, _ = self.preprocessor.transform(df_current)
        
        if hasattr(self.model, "predict_calibrated_proba"):
            current_prob = float(self.model.predict_calibrated_proba(X_current)[0, 1])
        elif hasattr(self.model, "predict_proba"):
            current_prob = float(self.model.predict_proba(X_current)[0, 1])
        else:
            current_prob = 0.5
            
        current_risk_pct = round(current_prob * 100, 1)
        risk_level = "High" if current_prob >= 0.7 else ("Medium" if current_prob >= 0.4 else "Low")
        
        modified_data = customer_data.copy()
        recommended_actions = []
        target_package = self.catalog["loyalty_saver_12m"]["name"]
        
        current_contract = customer_data.get("Contract", "Month-to-month")
        current_monthly = float(customer_data.get("MonthlyCharges", 70.0))
        current_support = customer_data.get("TechSupport", "No")
        current_payment = customer_data.get("PaymentMethod", "Electronic check")
        
        if current_contract == "Month-to-month":
            modified_data["Contract"] = "One year"
            recommended_actions.append("Ký cam kết gia hạn hợp đồng 12 tháng (Tặng 01 tháng cước miễn phí).")
            
        if current_monthly > 65.0:
            new_charge = round(current_monthly * 0.70, 2)
            modified_data["MonthlyCharges"] = new_charge
            recommended_actions.append(f"Chuyển sang {self.catalog['loyalty_saver_12m']['name']}: Cước giảm từ ${current_monthly} xuống ${new_charge}/tháng.")
            
        if current_support == "No":
            modified_data["TechSupport"] = "Yes"
            modified_data["DeviceProtection"] = "Yes"
            recommended_actions.append(f"Kích hoạt {self.catalog['vip_care']['name']} miễn phí 06 tháng.")
            
        if current_payment == "Electronic check":
            modified_data["PaymentMethod"] = "Credit card (automatic)"
            recommended_actions.append("Đăng ký thanh toán tự động liên kết thẻ để nhận hoàn tiền 5% hàng tháng.")
            
        df_sim = pd.DataFrame([modified_data])
        X_sim, _ = self.preprocessor.transform(df_sim)
        
        if hasattr(self.model, "predict_calibrated_proba"):
            simulated_prob = float(self.model.predict_calibrated_proba(X_sim)[0, 1])
        elif hasattr(self.model, "predict_proba"):
            simulated_prob = float(self.model.predict_proba(X_sim)[0, 1])
        else:
            simulated_prob = current_prob * 0.6
            
        simulated_risk_pct = round(simulated_prob * 100, 1)
        risk_reduction_pct = round(current_risk_pct - simulated_risk_pct, 1)
        new_risk_level = "High" if simulated_prob >= 0.7 else ("Medium" if simulated_prob >= 0.4 else "Low")
        
        # Expected-value economics over a 12-month horizon:
        # revenue is only realised if the subscriber stays, so each scenario is
        # weighted by its retention probability (1 - P(churn)).
        new_monthly = float(modified_data["MonthlyCharges"])
        ev_no_action = (1.0 - current_prob) * current_monthly * 12
        ev_with_action = (1.0 - simulated_prob) * new_monthly * 12
        net_retention_value = round(ev_with_action - ev_no_action, 2)
        

        action_card = {
            "customer_id": customer_data.get("customerID", "Unknown"),
            "current_churn_risk": current_risk_pct,
            "current_risk_level": risk_level,
            "root_causes": top_root_causes if top_root_causes else ["Chi phí cước biến động", "Chưa có cam kết dài hạn"],
            "recommended_package": target_package,
            "prescribed_actions": recommended_actions,
            "prescriptive_action": {
                "recommended_package": target_package,
                "actions": recommended_actions,
            },
            "counterfactual_simulation": {
                "before_risk_pct": current_risk_pct,
                "after_risk_pct": simulated_risk_pct,
                "risk_reduction_pct": risk_reduction_pct,
                "new_risk_level": new_risk_level,
                "is_effective": bool(risk_reduction_pct > 0),
            },
            "financial_impact": {
                "expected_revenue_no_action_12m": round(ev_no_action, 2),
                "expected_revenue_with_action_12m": round(ev_with_action, 2),
                "net_retention_value_12m": net_retention_value,
                "monthly_charge_saved": round(current_monthly - new_monthly, 2),
            },
            "retention_status": "Intervention Recommended" if current_risk_pct >= 40.0 else "Stable - Monitor Only"
        }
        return action_card
