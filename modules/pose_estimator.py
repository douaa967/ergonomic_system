"""
pose_estimator.py
Estimation de pose humaine via MediaPipe (webcam USB, sans OAK-D).
Fusion multi-vues : single / dual / triangulation complète (3 caméras).
"""

import logging
import math
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger("PoseEstimator")

try:
    import mediapipe as mp
    MP_AVAILABLE = True
    mp_pose      = mp.solutions.pose
except ImportError:
    MP_AVAILABLE = False
    logger.warning("MediaPipe non installé – mode simulation activé")

# ── Indices landmarks MediaPipe ───────────────────────────────────────────────
LANDMARKS = {
    "nose":           0,
    "left_eye":       2,  "right_eye":      5,
    "left_ear":       7,  "right_ear":      8,
    "left_shoulder":  11, "right_shoulder": 12,
    "left_elbow":     13, "right_elbow":    14,
    "left_wrist":     15, "right_wrist":    16,
    "left_hip":       23, "right_hip":      24,
    "left_knee":      25, "right_knee":     26,
    "left_ankle":     27, "right_ankle":    28,
}


class PoseEstimator:

    def __init__(self, det_conf: float = 0.5, trk_conf: float = 0.5):
        self._solvers: Dict[str, object] = {}
        self._latest_skeleton: Optional[Dict] = None
        if MP_AVAILABLE:
            for pos in ["front", "left", "right"]:
                self._solvers[pos] = mp_pose.Pose(
                    min_detection_confidence=det_conf,
                    min_tracking_confidence=trk_conf,
                    model_complexity=1,
                    smooth_landmarks=True,
                    enable_segmentation=False,
                )
            logger.info("MediaPipe Pose initialisé (3 vues)")
        else:
            logger.warning("Mode simulation : keypoints générés synthétiquement")

    # ── Estimation par frame ──────────────────────────────────────────────

    def estimate(self, frames: List[Dict]) -> List[Dict]:
        return [r for f in frames for r in [self._estimate_single(f)] if r]

    def _estimate_single(self, frame: Dict) -> Optional[Dict]:
        pos = frame["position"]
        bgr = frame.get("rgb")

        if bgr is None:
            return None

        if not MP_AVAILABLE:
            return self._simulate(pos, frame["timestamp"])

        # OpenCV → RGB pour MediaPipe
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        solver = self._solvers.get(pos)
        if solver is None:
            return None

        result = solver.process(rgb)
        if not result.pose_landmarks:
            return None

        h, w = bgr.shape[:2]
        keypoints = {}
        for name, idx in LANDMARKS.items():
            lm = result.pose_landmarks.landmark[idx]
            keypoints[name] = {
                "x":          lm.x * w,
                "y":          lm.y * h,
                "z":          lm.z,          # relatif, sans unité réelle
                "depth_mm":   abs(lm.z) * 2000,  # estimation approchée
                "visibility": float(lm.visibility),
            }

        return {"position": pos, "timestamp": frame["timestamp"],
                "keypoints": keypoints}

    # ── Fusion multi-vues ─────────────────────────────────────────────────

    def fuse_multi_view(self, poses: List[Dict], n_cams: int) -> Dict:
        if not poses:
            return self._empty_skeleton()
        if n_cams == 1 or len(poses) == 1:
            sk = self._single_to_3d(poses[0])
        elif n_cams == 2 or len(poses) == 2:
            sk = self._dual_fusion(poses[0], poses[1])
        else:
            sk = self._triangulate(poses)
        self._latest_skeleton = sk
        return sk

    def _single_to_3d(self, pose: Dict) -> Dict:
        joints = {}
        for name, kp in pose["keypoints"].items():
            joints[name] = {
                "x": kp["x"], "y": kp["y"],
                "z": kp.get("depth_mm", abs(kp.get("z", 0)) * 2000),
                "confidence": kp.get("visibility", 1.0),
            }
        return {"joints": joints, "mode": "single_view",
                "timestamp": pose["timestamp"]}

    def _dual_fusion(self, p1: Dict, p2: Dict) -> Dict:
        joints = {}
        for name in LANDMARKS:
            k1 = p1["keypoints"].get(name, {})
            k2 = p2["keypoints"].get(name, {})
            v1, v2 = k1.get("visibility", 0.0), k2.get("visibility", 0.0)
            total  = v1 + v2 + 1e-6
            joints[name] = {
                "x": (k1.get("x", 0)*v1 + k2.get("x", 0)*v2) / total,
                "y": (k1.get("y", 0)*v1 + k2.get("y", 0)*v2) / total,
                "z": (k1.get("depth_mm", 0)*v1 + k2.get("depth_mm", 0)*v2) / total,
                "confidence": max(v1, v2),
            }
        return {"joints": joints, "mode": "dual_view",
                "timestamp": p1["timestamp"]}

    def _triangulate(self, poses: List[Dict]) -> Dict:
        joints = {}
        for name in LANDMARKS:
            kps = [p["keypoints"].get(name, {}) for p in poses]
            vis = [k.get("visibility", 0.5) for k in kps]
            tot = sum(vis) + 1e-6
            joints[name] = {
                "x": sum(k.get("x",0)*w for k,w in zip(kps,vis)) / tot,
                "y": sum(k.get("y",0)*w for k,w in zip(kps,vis)) / tot,
                "z": sum(k.get("depth_mm",0)*w for k,w in zip(kps,vis)) / tot,
                "confidence": max(vis),
            }
        return {"joints": joints, "mode": "multi_view_3d",
                "timestamp": poses[0]["timestamp"]}

    # ── Simulation (sans caméra) ──────────────────────────────────────────

    def _simulate(self, pos: str, ts: float) -> Dict:
        t = ts * 0.5
        base = {
            "nose":           (320, 80),
            "left_shoulder":  (250,180), "right_shoulder":(390,180),
            "left_elbow":     (210,280), "right_elbow":   (430,280),
            "left_wrist":     (190,370), "right_wrist":   (450,370),
            "left_hip":       (270,340), "right_hip":     (370,340),
            "left_knee":      (260,460), "right_knee":    (380,460),
            "left_ankle":     (255,560), "right_ankle":   (385,560),
            "left_eye":       (305, 65), "right_eye":     (335, 65),
            "left_ear":       (285, 80), "right_ear":     (355, 80),
        }
        kps = {}
        for name, (bx, by) in base.items():
            kps[name] = {
                "x":          bx + 5*math.sin(t + hash(name+"x")%10),
                "y":          by + 5*math.cos(t + hash(name+"y")%10),
                "z":          -0.1,
                "depth_mm":   800 + 50*math.sin(t),
                "visibility": 0.95,
            }
        return {"position": pos, "timestamp": ts, "keypoints": kps}

    @staticmethod
    def _empty_skeleton() -> Dict:
        return {"joints": {n: {"x":0,"y":0,"z":0,"confidence":0}
                           for n in LANDMARKS},
                "mode": "empty", "timestamp": time.time()}