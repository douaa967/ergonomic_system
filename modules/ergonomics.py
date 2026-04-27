"""
ergonomic_scorer.py – RULA & REBA ergonomic risk assessment.
Implements standard scoring tables from published ergonomic guidelines.
"""

import logging
import time
from typing import Dict, Optional

logger = logging.getLogger('ErgonomicScorer')

RISK_LEVELS = {
    1: "Acceptable",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Critical",
}

def _risk_label(score: int, max_score: int = 10) -> str:
    ratio = score / max_score
    if ratio < 0.2:  return "Acceptable"
    if ratio < 0.4:  return "Low"
    if ratio < 0.6:  return "Moderate"
    if ratio < 0.8:  return "High"
    return "Critical"

def _risk_color(label: str) -> str:
    return {"Acceptable": "#22c55e", "Low": "#84cc16",
            "Moderate":   "#f59e0b", "High": "#ef4444",
            "Critical":   "#7c3aed"}.get(label, "#6b7280")


# ═══════════════════════════════════════════════════════════════════════════
#  RULA Tables
# ═══════════════════════════════════════════════════════════════════════════

def _rula_upper_arm_score(angle: float) -> int:
    if angle < 20:   return 1
    if angle < 45:   return 2
    if angle < 90:   return 3
    return 4

def _rula_lower_arm_score(angle: float) -> int:
    if 60 <= angle <= 100: return 1
    return 2

def _rula_wrist_score(angle: float) -> int:
    if angle < 15:  return 1
    if angle < 30:  return 2
    return 3

def _rula_neck_score(angle: float) -> int:
    if angle < 10:  return 1
    if angle < 20:  return 2
    if angle < 30:  return 3
    return 4

def _rula_trunk_score(angle: float) -> int:
    if angle < 10:  return 1
    if angle < 20:  return 2
    if angle < 60:  return 3
    return 4

# RULA Table A – upper arm × lower arm × wrist (simplified)
RULA_TABLE_A = [
    [1, 2, 2, 2, 3, 3, 3],
    [2, 2, 2, 3, 3, 3, 4],
    [2, 3, 3, 3, 4, 4, 4],
    [3, 3, 3, 4, 4, 4, 5],
]

# RULA Table B – neck × trunk (simplified 4×5)
RULA_TABLE_B = [
    [1, 2, 3, 4, 5],
    [2, 3, 4, 5, 6],
    [3, 4, 5, 6, 7],
    [4, 5, 6, 7, 8],
]

# RULA Table C – combined
RULA_TABLE_C = [
    [1, 2, 3, 4, 5, 6, 7, 8],
    [1, 2, 3, 4, 5, 6, 7, 8],
    [3, 3, 3, 4, 5, 7, 8, 8],
    [3, 3, 3, 4, 6, 7, 8, 9],
    [4, 4, 4, 5, 7, 8, 9, 9],
    [4, 4, 5, 6, 7, 8, 9, 9],
    [5, 5, 6, 7, 7, 8, 9, 9],
]


# ═══════════════════════════════════════════════════════════════════════════
#  REBA Tables (simplified)
# ═══════════════════════════════════════════════════════════════════════════

def _reba_neck_score(angle: float) -> int:
    return 1 if angle < 20 else 2

def _reba_trunk_score(angle: float) -> int:
    if angle < 5:   return 1
    if angle < 20:  return 2
    if angle < 60:  return 3
    return 4

def _reba_legs_score(knee_angle: float) -> int:
    if knee_angle < 30:  return 1
    if knee_angle < 60:  return 2
    return 3

def _reba_upper_arm_score(angle: float) -> int:
    if angle < 20:  return 1
    if angle < 45:  return 2
    if angle < 90:  return 3
    return 4

def _reba_lower_arm_score(angle: float) -> int:
    return 1 if 60 <= angle <= 100 else 2

def _reba_wrist_score(angle: float) -> int:
    return 1 if angle < 15 else 2

REBA_TABLE_A = [
    [1, 2, 2, 3],
    [2, 3, 3, 4],
    [3, 4, 4, 5],
    [4, 5, 5, 6],
]

REBA_TABLE_B = [
    [1, 2, 2],
    [1, 2, 3],
    [3, 4, 5],
    [4, 5, 5],
]

REBA_TABLE_C = [
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
    [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
    [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
    [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 11, 11, 11, 11],
    [8, 8, 8, 9, 10, 10, 10, 10, 11, 11, 11, 11],
    [9, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 12],
    [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
]


# ═══════════════════════════════════════════════════════════════════════════
#  Scorer
# ═══════════════════════════════════════════════════════════════════════════

class ErgonomicScorer:

    def __init__(self):
        self._latest_rula: Dict = {}
        self._latest_reba: Dict = {}

    # ── RULA ──────────────────────────────────────────────────────────────

    def compute_rula(self, angles: Dict, load_kg: float = 0,
                     muscle_use: int = 0) -> Dict:
        ua   = _rula_upper_arm_score(angles.get("shoulder_avg", 0))
        la   = _rula_lower_arm_score(angles.get("elbow_avg", 90))
        wr   = _rula_wrist_score(angles.get("wrist_avg", 0))
        neck = _rula_neck_score(angles.get("neck_flexion", 0))
        trk  = _rula_trunk_score(angles.get("trunk_flexion", 0))

        # Score A (limb group)
        a_idx_row = min(ua - 1, len(RULA_TABLE_A) - 1)
        a_idx_col = min(la + wr - 2, len(RULA_TABLE_A[0]) - 1)
        score_a   = RULA_TABLE_A[a_idx_row][a_idx_col]
        score_a   = min(score_a + (1 if load_kg > 10 else 0) + muscle_use, 8)

        # Score B (neck/trunk group)
        b_idx_row = min(neck - 1, len(RULA_TABLE_B) - 1)
        b_idx_col = min(trk - 1, len(RULA_TABLE_B[0]) - 1)
        score_b   = RULA_TABLE_B[b_idx_row][b_idx_col]
        score_b   = min(score_b, 8)

        # Final RULA score from Table C
        c_row = min(score_a - 1, len(RULA_TABLE_C) - 1)
        c_col = min(score_b - 1, len(RULA_TABLE_C[0]) - 1)
        final = RULA_TABLE_C[c_row][c_col]

        label = _risk_label(final, 7)
        result = {
            "score":          final,
            "risk_level":     label,
            "risk_color":     _risk_color(label),
            "score_a":        score_a,
            "score_b":        score_b,
            "upper_arm":      ua,
            "lower_arm":      la,
            "wrist":          wr,
            "neck":           neck,
            "trunk":          trk,
            "action_needed":  final >= 4,
            "timestamp":      time.time(),
        }
        self._latest_rula = result
        return result

    # ── REBA ──────────────────────────────────────────────────────────────

    def compute_reba(self, angles: Dict, load_kg: float = 0,
                     coupling: int = 0, activity: int = 0) -> Dict:
        neck = _reba_neck_score(angles.get("neck_flexion", 0))
        trk  = _reba_trunk_score(angles.get("trunk_flexion", 0))
        legs = _reba_legs_score(angles.get("knee_avg", 0))
        ua   = _reba_upper_arm_score(angles.get("shoulder_avg", 0))
        la   = _reba_lower_arm_score(angles.get("elbow_avg", 90))
        wr   = _reba_wrist_score(angles.get("wrist_avg", 0))

        # Group A: neck + trunk + legs
        a_idx_row = min(trk - 1, len(REBA_TABLE_A) - 1)
        a_idx_col = min(legs + neck - 2, len(REBA_TABLE_A[0]) - 1)
        score_a   = REBA_TABLE_A[a_idx_row][a_idx_col]

        # Load modifier
        if load_kg > 10:     score_a += 2
        elif load_kg > 5:    score_a += 1

        # Group B: upper arm + lower arm + wrist
        b_idx_row = min(ua - 1, len(REBA_TABLE_B) - 1)
        b_idx_col = min(la + wr - 2, len(REBA_TABLE_B[0]) - 1)
        score_b   = REBA_TABLE_B[b_idx_row][b_idx_col]
        score_b   = min(score_b + coupling, 12)

        # Table C → final
        c_row  = min(score_a - 1, len(REBA_TABLE_C) - 1)
        c_col  = min(score_b - 1, len(REBA_TABLE_C[0]) - 1)
        final  = REBA_TABLE_C[c_row][c_col] + activity

        label = _risk_label(final, 12)
        result = {
            "score":          final,
            "risk_level":     label,
            "risk_color":     _risk_color(label),
            "score_a":        score_a,
            "score_b":        score_b,
            "neck":           neck,
            "trunk":          trk,
            "legs":           legs,
            "upper_arm":      ua,
            "lower_arm":      la,
            "wrist":          wr,
            "action_needed":  final >= 4,
            "timestamp":      time.time(),
        }
        self._latest_reba = result
        return result

    def get_rula_breakdown(self) -> Dict:
        return self._latest_rula

    def get_reba_breakdown(self) -> Dict:
        return self._latest_reba