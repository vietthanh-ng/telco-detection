import json
import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


class LogisticRegressionFromScratch:
    def __init__(
        self,
        learning_rate: float = 0.05,
        num_iterations: int = 1500,
        lambda_reg: float = 0.01,
        class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
        early_stopping: bool = True,
        patience: int = 40,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.lambda_reg = lambda_reg
        self.class_weight = class_weight
        self.early_stopping = early_stopping
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose
        
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.train_loss_history: List[float] = []
        self.val_loss_history: List[float] = []
        self.computed_class_weights: Dict[int, float] = {0: 1.0, 1: 1.0}
        self.n_features_in_: int = 0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def _compute_class_weights(self, y: np.ndarray) -> np.ndarray:
        n_samples = len(y)
        n_pos = np.sum(y == 1)
        n_neg = np.sum(y == 0)

        if self.class_weight == "balanced":
            w0 = n_samples / (2.0 * n_neg) if n_neg > 0 else 1.0
            w1 = n_samples / (2.0 * n_pos) if n_pos > 0 else 1.0
            self.computed_class_weights = {0: float(w0), 1: float(w1)}
        elif isinstance(self.class_weight, dict):
            w0 = self.class_weight.get(0, 1.0)
            w1 = self.class_weight.get(1, 1.0)
            self.computed_class_weights = {0: float(w0), 1: float(w1)}
        else:
            self.computed_class_weights = {0: 1.0, 1: 1.0}

        sample_weights = np.where(y == 1, self.computed_class_weights[1], self.computed_class_weights[0])
        return sample_weights

    def _compute_loss(
        self,
        y_true: np.ndarray,
        y_pred_prob: np.ndarray,
        sample_weights: Optional[np.ndarray] = None
    ) -> float:
        eps = 1e-15
        p = np.clip(y_pred_prob, eps, 1.0 - eps)
        
        if sample_weights is not None:
            bce = - (sample_weights * (y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
            loss = np.sum(bce) / np.sum(sample_weights)
        else:
            bce = - (y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
            loss = np.mean(bce)

        if self.weights is not None:
            l2_loss = 0.5 * self.lambda_reg * np.sum(self.weights ** 2)
            loss += l2_loss

        return float(loss)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> "LogisticRegressionFromScratch":
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        self.weights = rng.normal(loc=0.0, scale=0.01, size=n_features)
        self.bias = 0.0

        sample_weights = self._compute_class_weights(y)
        weight_sum = np.sum(sample_weights)

        X_val, y_val, sample_weights_val = None, None, None
        if eval_set is not None:
            X_val, y_val = eval_set
            sample_weights_val = np.where(
                y_val == 1,
                self.computed_class_weights[1],
                self.computed_class_weights[0]
            )

        best_val_loss = float("inf")
        best_weights = self.weights.copy()
        best_bias = self.bias
        patience_counter = 0
        self.best_iteration_ = 0
        self.stopped_early_ = False

        self.train_loss_history = []
        self.val_loss_history = []

        for i in range(self.num_iterations):
            linear_output = np.dot(X, self.weights) + self.bias
            y_pred_prob = self._sigmoid(linear_output)

            train_loss = self._compute_loss(y, y_pred_prob, sample_weights)
            self.train_loss_history.append(train_loss)

            if X_val is not None and y_val is not None:
                val_prob = self._sigmoid(np.dot(X_val, self.weights) + self.bias)
                val_loss = self._compute_loss(y_val, val_prob, sample_weights_val)
                self.val_loss_history.append(val_loss)

                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_weights = self.weights.copy()
                    best_bias = self.bias
                    patience_counter = 0
                    self.best_iteration_ = i + 1
                else:
                    patience_counter += 1

                if self.early_stopping and patience_counter >= self.patience:
                    self.weights = best_weights
                    self.bias = best_bias
                    self.stopped_early_ = True
                    break

            error = (y_pred_prob - y) * sample_weights
            grad_w = (np.dot(X.T, error) / weight_sum) + (self.lambda_reg * self.weights)
            grad_b = np.sum(error) / weight_sum

            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

        if X_val is not None and best_weights is not None:
            self.weights = best_weights
            self.bias = best_bias

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ValueError("Model is not fitted yet.")
        linear_output = np.dot(X, self.weights) + self.bias
        prob_pos = self._sigmoid(linear_output)
        prob_neg = 1.0 - prob_pos
        return np.vstack([prob_neg, prob_pos]).T

    def predict_calibrated_proba(self, X: np.ndarray) -> np.ndarray:
        """Prior-odds recalibrated probability removing class_weight bias."""
        if self.weights is None:
            raise ValueError("Model is not fitted yet.")
        w0 = float(self.computed_class_weights.get(0, 1.0))
        w1 = float(self.computed_class_weights.get(1, 1.0))
        log_odds_shift = float(np.log(w1 / w0)) if (w0 > 0.0 and w1 > 0.0) else 0.0
        calibrated_logit = np.dot(X, self.weights) + self.bias - log_odds_shift
        prob_pos = self._sigmoid(calibrated_logit)
        return np.vstack([1.0 - prob_pos, prob_pos]).T

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        prob = self.predict_proba(X)[:, 1]
        return (prob >= threshold).astype(int)

    def save_weights(self, file_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        if file_path.endswith(".json"):
            data = {
                "weights": self.weights.tolist() if self.weights is not None else [],
                "bias": float(self.bias),
                "learning_rate": self.learning_rate,
                "lambda_reg": self.lambda_reg,
                "computed_class_weights": self.computed_class_weights,
                "n_features_in": self.n_features_in_,
            }
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        else:
            np.savez_compressed(
                file_path,
                weights=self.weights if self.weights is not None else np.array([]),
                bias=np.array([self.bias]),
                computed_class_weights=np.array([self.computed_class_weights[0], self.computed_class_weights[1]]),
            )

    def load_weights(self, file_path: str):
        if file_path.endswith(".json"):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.weights = np.array(data["weights"], dtype=np.float64)
            self.bias = float(data["bias"])
            self.computed_class_weights = {0: data["computed_class_weights"]["0"], 1: data["computed_class_weights"]["1"]}
            self.n_features_in_ = data["n_features_in"]
        else:
            data = np.load(file_path)
            self.weights = data["weights"]
            bias_arr = np.ravel(data["bias"])
            self.bias = float(bias_arr[0]) if len(bias_arr) > 0 else 0.0
            if "computed_class_weights" in data:
                cw = data["computed_class_weights"]
                self.computed_class_weights = {0: float(cw[0]), 1: float(cw[1])}
            self.n_features_in_ = len(self.weights)


class ModelEvaluator:
    @staticmethod
    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        y_true = np.asarray(y_true, dtype=int)
        y_pred = np.asarray(y_pred, dtype=int)
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tp = np.sum((y_true == 1) & (y_pred == 1))
        return np.array([[tn, fp], [fn, tp]], dtype=int)

    @staticmethod
    def compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        cm = ModelEvaluator.confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        
        total = tn + fp + fn + tp
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        prec_0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        rec_0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_0 = (2 * prec_0 * rec_0) / (prec_0 + rec_0) if (prec_0 + rec_0) > 0 else 0.0
        f1_macro = (f1 + f1_0) / 2.0
        
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1_score": float(f1),
            "f1_macro": float(f1_macro),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        }

    @staticmethod
    def roc_curve_and_auc(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        y_true = np.asarray(y_true, dtype=int)
        y_proba = np.asarray(y_proba, dtype=float)
        
        desc_score_indices = np.argsort(y_proba)[::-1]
        y_true_sorted = y_true[desc_score_indices]
        
        n_pos = np.sum(y_true == 1)
        n_neg = np.sum(y_true == 0)
        
        if n_pos == 0 or n_neg == 0:
            return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5
            
        tps = np.cumsum(y_true_sorted == 1)
        fps = np.cumsum(y_true_sorted == 0)
        
        tpr = np.concatenate([[0.0], tps / n_pos])
        fpr = np.concatenate([[0.0], fps / n_neg])
        
        if hasattr(np, "trapezoid"):
            roc_auc = float(np.trapezoid(tpr, fpr))
        elif hasattr(np, "trapz"):
            roc_auc = float(np.trapz(tpr, fpr))
        else:
            roc_auc = float(np.sum((tpr[1:] + tpr[:-1]) * np.diff(fpr) / 2.0))
        return fpr, tpr, abs(roc_auc)

    @staticmethod
    def pr_curve_and_auc(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        y_true = np.asarray(y_true, dtype=int)
        y_proba = np.asarray(y_proba, dtype=float)
        
        desc_score_indices = np.argsort(y_proba)[::-1]
        y_true_sorted = y_true[desc_score_indices]
        
        n_pos = np.sum(y_true == 1)
        if n_pos == 0:
            return np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0
            
        tps = np.cumsum(y_true_sorted == 1)
        fps = np.cumsum(y_true_sorted == 0)
        
        recall = tps / n_pos
        precision = tps / (tps + fps)
        
        recall = np.concatenate([[0.0], recall])
        precision = np.concatenate([[1.0], precision])
        
        recall_diffs = np.diff(recall)
        pr_auc = float(np.sum(recall_diffs * precision[1:]))
        
        return recall, precision, abs(pr_auc)

    @staticmethod
    def find_optimal_threshold(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        metric: str = "f1_macro"
    ) -> Tuple[float, float]:
        thresholds = np.linspace(0.05, 0.95, 91)
        best_threshold = 0.5
        best_score = -1.0

        for th in thresholds:
            y_pred = (y_proba >= th).astype(int)
            metrics = ModelEvaluator.compute_basic_metrics(y_true, y_pred)
            score = metrics.get(metric, 0.0)
            if score > best_score:
                best_score = score
                best_threshold = float(th)

        return best_threshold, float(best_score)
