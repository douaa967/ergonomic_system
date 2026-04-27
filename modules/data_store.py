"""
DataStore - In-memory ring buffer for real-time data access.
"""

from typing import Dict, List, Optional
import statistics


class DataStore:
    """In-memory ring buffer for real-time data access."""

    def __init__(self, max_size: int = 500):
        self._buffer: List[Dict] = []
        self._max = max_size

    def push(self, payload: Dict):
        """Add a new data point to the buffer."""
        self._buffer.append(payload)
        if len(self._buffer) > self._max:
            self._buffer.pop(0)

    def get_latest(self) -> Optional[Dict]:
        """Get the most recent data point."""
        return self._buffer[-1] if self._buffer else None

    def get_history(self, limit: int = 100) -> List[Dict]:
        """Get historical data points."""
        return self._buffer[-limit:]

    def get_joint_statistics(self) -> Dict:
        """Get statistics for joint angles."""
        if not self._buffer:
            return {}
        
        stats = {}
        joint_keys = ["neck_flexion", "trunk_flexion", "shoulder_avg",
                      "elbow_avg", "wrist_avg", "knee_avg"]
        
        for key in joint_keys:
            vals = [f.get("joint_angles", {}).get(key, 0) for f in self._buffer]
            vals = [v for v in vals if v != 0]
            if vals:
                stats[key] = {
                    "current": round(vals[-1], 2),
                    "mean": round(statistics.mean(vals), 2),
                    "max": round(max(vals), 2),
                    "min": round(min(vals), 2),
                }
        
        # Add RULA/REBA statistics
        rula_vals = [f.get("rula", {}).get("score", 0) if isinstance(f.get("rula"), dict) else f.get("rula", 0) 
                     for f in self._buffer]
        rula_vals = [v for v in rula_vals if v > 0]
        if rula_vals:
            stats["rula"] = {
                "current": round(rula_vals[-1], 2),
                "mean": round(statistics.mean(rula_vals), 2),
                "max": round(max(rula_vals), 2),
            }
        
        reba_vals = [f.get("reba", {}).get("score", 0) if isinstance(f.get("reba"), dict) else f.get("reba", 0) 
                     for f in self._buffer]
        reba_vals = [v for v in reba_vals if v > 0]
        if reba_vals:
            stats["reba"] = {
                "current": round(reba_vals[-1], 2),
                "mean": round(statistics.mean(reba_vals), 2),
                "max": round(max(reba_vals), 2),
            }
        
        return stats
    
    def clear(self):
        """Clear all data from the buffer."""
        self._buffer.clear()
    
    def get_size(self) -> int:
        """Get the current buffer size."""
        return len(self._buffer)
