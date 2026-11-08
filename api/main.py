import os
import sys
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np

from src.preprocessing import TelcoDataPreprocessor
from src.model import LogisticRegressionFromScratch
from src.retention import TelcoModelExplainer, PrescriptiveRetentionEngine


class CustomerDataSchema(BaseModel):
    customerID: Optional[str] = Field("CUST-001")
    gender: str = Field("Female")
    SeniorCitizen: int = Field(0)
    Partner: str = Field("No")
    Dependents: str = Field("No")
    tenure: int = Field(3, ge=0, le=100)
    PhoneService: str = Field("Yes")
    MultipleLines: str = Field("No")
    InternetService: str = Field("Fiber optic")
    OnlineSecurity: str = Field("No")
    OnlineBackup: str = Field("No")
    DeviceProtection: str = Field("No")
    TechSupport: str = Field("No")
    StreamingTV: str = Field("Yes")
    StreamingMovies: str = Field("No")
    Contract: str = Field("Month-to-month")
    PaperlessBilling: str = Field("Yes")
    PaymentMethod: str = Field("Electronic check")
    MonthlyCharges: float = Field(89.5, ge=0.0)
    TotalCharges: float = Field(268.5, ge=0.0)


class TelcoChurnService:
    def __init__(self):
        self.preprocessor = TelcoDataPreprocessor()
        state_path = os.path.join(project_root, "src", "preprocessor_state.json")
        if os.path.exists(state_path):
            self.preprocessor.load_state(state_path)

        self.model = LogisticRegressionFromScratch()
        weights_path_npz = os.path.join(project_root, "src", "scratch_lr_weights.npz")
        weights_path_json = os.path.join(project_root, "src", "model_weights.json")
        alt_weights_npz = os.path.join(project_root, "src", "models", "scratch_lr_weights.npz")

        def _load_optimal_threshold(root_dir: str, fallback: float = 0.64) -> float:
            summary_path = os.path.join(root_dir, "docs", "benchmark_summary.json")
            if os.path.exists(summary_path):
                try:
                    import json as _json
                    with open(summary_path, "r", encoding="utf-8") as _f:
                        _data = _json.load(_f)
                    if "NumPy Scratch" in _data and "Optimal Threshold" in _data["NumPy Scratch"]:
                        return float(_data["NumPy Scratch"]["Optimal Threshold"])
                    bench = _data.get("benchmark_results", {})
                    if "NumPy_Logistic_Regression_Scratch" in bench:
                        return float(bench["NumPy_Logistic_Regression_Scratch"].get("decision_threshold", fallback))
                except Exception:
                    return fallback
            return fallback

        if os.path.exists(weights_path_npz):
            self.model.load_weights(weights_path_npz)
            self.decision_threshold = _load_optimal_threshold(project_root)
        elif os.path.exists(weights_path_json):
            self.model.load_weights(weights_path_json)
            self.decision_threshold = _load_optimal_threshold(project_root)
        elif os.path.exists(alt_weights_npz):
            self.model.load_weights(alt_weights_npz)
            self.decision_threshold = _load_optimal_threshold(project_root)
        else:
            self.decision_threshold = 0.5

        self.explainer = TelcoModelExplainer(self.model, self.preprocessor.feature_names_)
        self.retention_engine = PrescriptiveRetentionEngine(self.model, self.preprocessor)

    def process(self, customer_dict: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.time()
        df = pd.DataFrame([customer_dict])
        X, _ = self.preprocessor.transform(df)

        top_causes = self.explainer.explain_instance(X[0], customer_dict, top_k=3)
        reasons_list = [c["human_readable_reason"] for c in top_causes]

        action_card = self.retention_engine.generate_action_card(
            customer_dict,
            top_root_causes=reasons_list,
            custom_threshold=self.decision_threshold
        )
        action_card["serving_latency_ms"] = round((time.time() - start_time) * 1000, 2)
        return action_card


app = FastAPI(
    title="Telco Churn Intelligence & AI Retention API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service: Optional[TelcoChurnService] = None

@app.on_event("startup")
def startup_event():
    global service
    service = TelcoChurnService()

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Telco Churn Prediction & Retention API",
        "endpoints": {
            "health": "/health",
            "predict_and_retain": "POST /predict-and-retain"
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "service_ready": service is not None}

@app.post("/predict-and-retain")
def predict_and_retain(payload: CustomerDataSchema):
    global service
    if service is None:
        service = TelcoChurnService()
    return service.process(payload.dict())
