"""
session_manager.py – Session lifecycle, CSV persistence, statistics.
"""
import csv
import json
import logging
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger('SessionManager')

SESSION_DIR = Path("data/sessions")
SESSION_DIR.mkdir(parents=True, exist_ok=True)

ANGLE_KEYS = [
    "neck_flexion", "trunk_flexion",
    "left_shoulder", "right_shoulder", "shoulder_avg",
    "left_elbow",   "right_elbow",   "elbow_avg",
    "left_wrist",   "right_wrist",   "wrist_avg",
    "left_hip",     "right_hip",     "hip_avg",
    "left_knee",    "right_knee",    "knee_avg",
]
CSV_FIELDS = (
    ["timestamp", "frame_count", "camera_mode",
     "rula_score", "reba_score", "risk_level",
     "is_anomaly", "ml_confidence"]
    + ANGLE_KEYS
)


class SessionManager:

    def __init__(self):
        self._sessions: Dict[str, Dict] = {}

    def create(self) -> str:
        sid = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = SESSION_DIR / f"session_{sid}.csv"
        meta = {
            "session_id":  sid,
            "start_time":  time.time(),
            "csv_path":    str(csv_path),
            "frame_count": 0,
        }
        self._sessions[sid] = meta

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

        logger.info(f"Session created: {sid}")
        return sid

    def record(self, session_id: str, payload: Dict):
        meta = self._sessions.get(session_id)
        if not meta:
            return

        row = {
            "timestamp":     payload.get("timestamp", ""),
            "frame_count":   payload.get("frame_count", 0),
            "camera_mode":   payload.get("camera_mode", ""),
            "rula_score":    payload.get("rula", {}).get("score", 0),
            "reba_score":    payload.get("reba", {}).get("score", 0),
            "risk_level":    payload.get("risk_level", ""),
            "is_anomaly":    payload.get("ml", {}).get("is_anomaly", False),
            "ml_confidence": payload.get("ml", {}).get("confidence", 0),
        }
        angles = payload.get("joint_angles", {})
        for k in ANGLE_KEYS:
            row[k] = angles.get(k, 0)

        try:
            with open(meta["csv_path"], "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
            meta["frame_count"] += 1
        except Exception as e:
            logger.error(f"CSV write error: {e}")

    def load(self, session_id: str) -> Optional[Dict]:
        meta = self._sessions.get(session_id)
        if not meta:
            # Try loading from disk
            csv_path = SESSION_DIR / f"session_{session_id}.csv"
            if csv_path.exists():
                meta = {"session_id": session_id, "csv_path": str(csv_path)}
            else:
                return None

        rows = []
        try:
            with open(meta["csv_path"], newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            pass
        return {"session_id": session_id, "rows": rows, "count": len(rows)}

    def list_sessions(self) -> List[Dict]:
        sessions = []
        for p in sorted(SESSION_DIR.glob("session_*.csv"), reverse=True):
            sid = p.stem.replace("session_", "")
            size = p.stat().st_size
            sessions.append({"session_id": sid, "file": p.name,
                              "size_kb": round(size / 1024, 1)})
        return sessions

    def get_csv_path(self, session_id: str) -> Optional[str]:
        p = SESSION_DIR / f"session_{session_id}.csv"
        return str(p) if p.exists() else None

    def compute_stats(self, session_id: str) -> Dict:
        data = self.load(session_id)
        if not data or not data["rows"]:
            return {}

        rows  = data["rows"]
        stats = {"session_id": session_id, "frame_count": len(rows)}

        for key in ["rula_score", "reba_score"] + ANGLE_KEYS:
            vals = []
            for r in rows:
                try:
                    vals.append(float(r.get(key, 0)))
                except (ValueError, TypeError):
                    pass
            if vals:
                stats[key] = {
                    "min":    round(min(vals), 2),
                    "max":    round(max(vals), 2),
                    "mean":   round(statistics.mean(vals), 2),
                    "stdev":  round(statistics.stdev(vals), 2) if len(vals) > 1 else 0,
                }

        risk_counts = {}
        for r in rows:
            rl = r.get("risk_level", "unknown")
            risk_counts[rl] = risk_counts.get(rl, 0) + 1
        stats["risk_distribution"] = risk_counts
        stats["anomaly_count"] = sum(
            1 for r in rows if str(r.get("is_anomaly", "")).lower() == "true")

        return stats


# ─────────────────────────────────────────────────────────────────────────────

class DataStore:
    """In-memory ring buffer for real-time data access."""

    def __init__(self, max_size: int = 500):
        self._buffer: List[Dict] = []
        self._max    = max_size

    def push(self, payload: Dict):
        self._buffer.append(payload)
        if len(self._buffer) > self._max:
            self._buffer.pop(0)

    def get_latest(self) -> Optional[Dict]:
        return self._buffer[-1] if self._buffer else None

    def get_history(self, limit: int = 100) -> List[Dict]:
        return self._buffer[-limit:]

    def get_joint_statistics(self) -> Dict:
        if not self._buffer:
            return {}
        stats = {}
        for key in ["neck_flexion", "trunk_flexion", "shoulder_avg",
                    "elbow_avg", "wrist_avg"]:
            vals = [f.get("joint_angles", {}).get(key, 0) for f in self._buffer]
            vals = [v for v in vals if v != 0]
            if vals:
                import statistics as st
                stats[key] = {
                    "current": round(vals[-1], 2),
                    "mean":    round(st.mean(vals), 2),
                    "max":     round(max(vals), 2),
                }
        return stats