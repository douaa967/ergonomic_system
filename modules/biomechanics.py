"""
biomech_analyzer.py – Joint angle computation using vector geometry.
Calculates angles for neck, back, shoulders, elbows, wrists, hips, knees.
"""

import logging
import math
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger('BiomechAnalyzer')


def _vec(a: Dict, b: Dict) -> np.ndarray:
    """3-D vector from joint A to joint B."""
    return np.array([b["x"] - a["x"], b["y"] - a["y"], b["z"] - a["z"]])


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in degrees between two 3-D vectors."""
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cos_theta))


def _joint_angle(a: Dict, b: Dict, c: Dict) -> float:
    """Angle at joint B formed by A-B-C."""
    v1 = _vec(b, a)
    v2 = _vec(b, c)
    return _angle_between(v1, v2)


def _midpoint(a: Dict, b: Dict) -> Dict:
    return {"x": (a["x"] + b["x"]) / 2,
            "y": (a["y"] + b["y"]) / 2,
            "z": (a["z"] + b["z"]) / 2}


class BiomechanicalAnalyzer:
    """Computes joint angles and body segment orientations from a 3-D skeleton."""

    def compute_angles(self, skeleton: Dict) -> Dict:
        j = skeleton.get("joints", {})

        def get(name) -> Optional[Dict]:
            jt = j.get(name)
            if jt and jt.get("confidence", 1.0) > 0.1:
                return jt
            return None

        angles = {}

        # ── Neck ──────────────────────────────────────────────────────────
        nose           = get("nose")
        l_shoulder     = get("left_shoulder")
        r_shoulder     = get("right_shoulder")
        if nose and l_shoulder and r_shoulder:
            mid_shoulder = _midpoint(l_shoulder, r_shoulder)
            neck_vec     = _vec(mid_shoulder, nose)
            vertical     = np.array([0, -1, 0])
            angles["neck_flexion"] = _angle_between(neck_vec, vertical)
        else:
            angles["neck_flexion"] = 0.0

        # ── Trunk / Back ──────────────────────────────────────────────────
        l_hip = get("left_hip")
        r_hip = get("right_hip")
        if l_shoulder and r_shoulder and l_hip and r_hip:
            mid_sh  = _midpoint(l_shoulder, r_shoulder)
            mid_hip = _midpoint(l_hip, r_hip)
            trunk   = _vec(mid_hip, mid_sh)
            vertical = np.array([0, -1, 0])
            angles["trunk_flexion"] = _angle_between(trunk, vertical)
        else:
            angles["trunk_flexion"] = 0.0

        # ── Upper Arms (shoulder abduction) ──────────────────────────────
        l_elbow = get("left_elbow")
        r_elbow = get("right_elbow")
        if l_shoulder and l_elbow and l_hip:
            angles["left_shoulder"]  = _joint_angle(l_elbow, l_shoulder, l_hip)
        else:
            angles["left_shoulder"] = 0.0

        if r_shoulder and r_elbow and r_hip:
            angles["right_shoulder"] = _joint_angle(r_elbow, r_shoulder, r_hip)
        else:
            angles["right_shoulder"] = 0.0

        # ── Elbow flexion ─────────────────────────────────────────────────
        l_wrist = get("left_wrist")
        r_wrist = get("right_wrist")
        if l_shoulder and l_elbow and l_wrist:
            angles["left_elbow"]  = _joint_angle(l_shoulder, l_elbow, l_wrist)
        else:
            angles["left_elbow"] = 0.0

        if r_shoulder and r_elbow and r_wrist:
            angles["right_elbow"] = _joint_angle(r_shoulder, r_elbow, r_wrist)
        else:
            angles["right_elbow"] = 0.0

        # ── Wrist deviation (simplified via forearm orientation) ──────────
        if l_elbow and l_wrist:
            forearm = _vec(l_elbow, l_wrist)
            ref     = np.array([1, 0, 0])
            angles["left_wrist"]  = min(_angle_between(forearm, ref), 90.0)
        else:
            angles["left_wrist"] = 0.0

        if r_elbow and r_wrist:
            forearm = _vec(r_elbow, r_wrist)
            ref     = np.array([-1, 0, 0])
            angles["right_wrist"] = min(_angle_between(forearm, ref), 90.0)
        else:
            angles["right_wrist"] = 0.0

        # ── Hip flexion ───────────────────────────────────────────────────
        l_knee = get("left_knee")
        r_knee = get("right_knee")
        if l_shoulder and l_hip and l_knee:
            angles["left_hip"]  = _joint_angle(l_shoulder, l_hip, l_knee)
        else:
            angles["left_hip"] = 0.0

        if r_shoulder and r_hip and r_knee:
            angles["right_hip"] = _joint_angle(r_shoulder, r_hip, r_knee)
        else:
            angles["right_hip"] = 0.0

        # ── Knee flexion ──────────────────────────────────────────────────
        l_ankle = get("left_ankle")
        r_ankle = get("right_ankle")
        if l_hip and l_knee and l_ankle:
            angles["left_knee"]  = _joint_angle(l_hip, l_knee, l_ankle)
        else:
            angles["left_knee"] = 0.0

        if r_hip and r_knee and r_ankle:
            angles["right_knee"] = _joint_angle(r_hip, r_knee, r_ankle)
        else:
            angles["right_knee"] = 0.0

        # ── Derived / averaged values ─────────────────────────────────────
        angles["shoulder_avg"] = (angles["left_shoulder"] + angles["right_shoulder"]) / 2
        angles["elbow_avg"]    = (angles["left_elbow"]    + angles["right_elbow"])    / 2
        angles["wrist_avg"]    = (angles["left_wrist"]    + angles["right_wrist"])    / 2
        angles["knee_avg"]     = (angles["left_knee"]     + angles["right_knee"])     / 2
        angles["hip_avg"]      = (angles["left_hip"]      + angles["right_hip"])      / 2

        # Round all angles
        for k in angles:
            angles[k] = round(angles[k], 2)

        return angles