"""
ml_predictor.py – TMS risk prediction pipeline.
LightGBM (classification) + SHAP (explainability) + Isolation Forest (anomaly detection).
"""

import logging
import os
import time
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger('MLPredictor')

RISK_LABELS = ["low", "moderate", "high", "critical"]
MODEL_PATH  = Path("data/models")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    logger.warning("LightGBM not installed – using rule-based fallback")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    from sklearn.ensemble import IsolationForest
    ISO_AVAILABLE = True
except ImportError:
    ISO_AVAILABLE = False
    logger.warning("scikit-learn not installed – anomaly detection disabled")


# ─── Feature extraction ───────────────────────────────────────────────────────

FEATURE_NAMES = [
    "neck_flexion", "trunk_flexion",
    "left_shoulder", "right_shoulder", "shoulder_avg",
    "left_elbow",   "right_elbow",   "elbow_avg",
    "left_wrist",   "right_wrist",   "wrist_avg",
    "left_hip",     "right_hip",     "hip_avg",
    "left_knee",    "right_knee",    "knee_avg",
]

def angles_to_features(angles: Dict) -> np.ndarray:
    return np.array([angles.get(f, 0.0) for f in FEATURE_NAMES], dtype=np.float32)


# ─── Rule-based fallback ──────────────────────────────────────────────────────

def rule_based_risk(angles: Dict) -> str:
    neck  = angles.get("neck_flexion", 0)
    trunk = angles.get("trunk_flexion", 0)
    sh    = angles.get("shoulder_avg", 0)
    score = 0
    if neck  > 30: score += 2
    elif neck > 20: score += 1
    if trunk > 60: score += 2
    elif trunk > 20: score += 1
    if sh    > 90: score += 2
    elif sh  > 45: score += 1

    if score >= 5: return "critical"
    if score >= 3: return "high"
    if score >= 1: return "moderate"
    return "low"


# ─── MLPredictor ─────────────────────────────────────────────────────────────

class MLPredictor:

    def __init__(self):
        self._lgb_model     = None
        self._iso_forest    = None
        self._explainer     = None
        self._history:   List[Dict] = []
        self._anomalies: List[Dict] = []
        self._latest:    Dict = {}
        self._shap_vals: Dict = {}
        self._load_or_init()

    # ── Model init ────────────────────────────────────────────────────────

    def _load_or_init(self):
        MODEL_PATH.mkdir(parents=True, exist_ok=True)
        lgb_file = MODEL_PATH / "lgb_tms.txt"
        iso_file = MODEL_PATH / "iso_forest.pkl"

        # LightGBM
        if LGB_AVAILABLE and lgb_file.exists():
            try:
                self._lgb_model = lgb.Booster(model_file=str(lgb_file))
                logger.info("LightGBM model loaded from disk")
            except Exception as e:
                logger.warning(f"LightGBM load failed: {e}")
        elif LGB_AVAILABLE:
            self._lgb_model = self._create_demo_lgb()

        # Isolation Forest
        if ISO_AVAILABLE and iso_file.exists():
            import pickle
            with open(iso_file, "rb") as f:
                self._iso_forest = pickle.load(f)
            logger.info("IsolationForest loaded")
        elif ISO_AVAILABLE:
            self._iso_forest = IsolationForest(
                n_estimators=100, contamination=0.05, random_state=42)
            # Warm-up with synthetic data
            synth = np.random.normal(40, 15, (200, len(FEATURE_NAMES)))
            self._iso_forest.fit(synth)

        # SHAP explainer
        if SHAP_AVAILABLE and self._lgb_model and LGB_AVAILABLE:
            try:
                self._explainer = shap.TreeExplainer(self._lgb_model)
            except Exception:
                pass

    def _create_demo_lgb(self):
        """Create a lightweight demo model trained on synthetic data."""
        import lightgbm as lgb
        np.random.seed(42)
        X = np.random.normal(40, 20, (500, len(FEATURE_NAMES))).astype(np.float32)
        y = np.clip((X[:, 0] + X[:, 1]) / 30, 0, 3).astype(int)
        ds = lgb.Dataset(X, label=y)
        params = {
            "objective":   "multiclass",
            "num_class":   4,
            "num_leaves":  15,
            "n_estimators": 50,
            "verbose":     -1,
        }
        model = lgb.train(params, ds, num_boost_round=50)
        model.save_model(str(MODEL_PATH / "lgb_tms.txt"))
        logger.info("Demo LightGBM model created and saved")
        return model

    # ── Prediction ────────────────────────────────────────────────────────

    def predict(self, angles: Dict) -> Dict:
        features = angles_to_features(angles)
        ts = time.time()

        # ── LightGBM prediction ──
        if self._lgb_model and LGB_AVAILABLE:
            try:
                probs = self._lgb_model.predict(features.reshape(1, -1))[0]
                cls   = int(np.argmax(probs))
                risk  = RISK_LABELS[cls]
                confidence = float(probs[cls])
            except Exception as e:
                logger.debug(f"LGB predict error: {e}")
                risk, confidence = rule_based_risk(angles), 0.6
                probs = [0.25] * 4
                cls   = RISK_LABELS.index(risk)
        else:
            risk  = rule_based_risk(angles)
            cls   = RISK_LABELS.index(risk)
            confidence = 0.7
            probs = [0.0] * 4
            probs[cls] = confidence

        # ── Anomaly detection ──
        is_anomaly = False
        anomaly_score = 0.0
        if self._iso_forest:
            try:
                score = self._iso_forest.score_samples(features.reshape(1, -1))[0]
                anomaly_score = float(score)
                is_anomaly    = score < -0.5
            except Exception:
                pass

        # ── SHAP explanation ──
        if self._explainer and SHAP_AVAILABLE:
            try:
                sv = self._explainer.shap_values(features.reshape(1, -1))
                shap_dict = {
                    FEATURE_NAMES[i]: float(sv[cls][0][i])
                    for i in range(len(FEATURE_NAMES))
                }
                self._shap_vals = {
                    "values":     shap_dict,
                    "top_factors": sorted(shap_dict.items(),
                                          key=lambda x: abs(x[1]),
                                          reverse=True)[:5],
                }
            except Exception:
                self._shap_vals = self._mock_shap(angles)
        else:
            self._shap_vals = self._mock_shap(angles)

        result = {
            "risk_level":    risk,
            "risk_class":    cls,
            "confidence":    round(confidence, 3),
            "probabilities": {RISK_LABELS[i]: round(float(p), 3) for i, p in enumerate(probs)},
            "is_anomaly":    is_anomaly,
            "anomaly_score": round(anomaly_score, 4),
            "shap":          self._shap_vals,
            "timestamp":     ts,
        }

        self._latest = result
        self._history.append(result)
        if len(self._history) > 500:
            self._history = self._history[-500:]

        if is_anomaly:
            self._anomalies.append({**result, "angles": angles})
            if len(self._anomalies) > 100:
                self._anomalies = self._anomalies[-100:]

        return result

    def _mock_shap(self, angles: Dict) -> Dict:
        items = [(k, round(v * 0.01, 3)) for k, v in angles.items()
                 if k in FEATURE_NAMES]
        items.sort(key=lambda x: abs(x[1]), reverse=True)
        return {"values": dict(items), "top_factors": items[:5]}

    # ── Accessors ─────────────────────────────────────────────────────────

    def get_latest_prediction(self) -> Dict:
        return self._latest

    def get_shap_explanation(self) -> Dict:
        return self._shap_vals

    def get_anomalies(self, limit: int = 20) -> List[Dict]:
        return self._anomalies[-limit:]