"""
=============================================================================
SYSTÈME INTELLIGENT MULTI-CAMÉRAS - ANALYSE ERGONOMIQUE EN TEMPS RÉEL
=============================================================================
Backend Flask Server - Production Grade
Platform: NVIDIA Jetson Orin / Ubuntu
Author: Ergonomic AI System
=============================================================================
"""

import os
import sys
import json
import time
import logging
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, jsonify, request, send_file, Response
from flask_socketio import SocketIO, emit
from flask_cors import CORS

# Internal modules
from modules.camera_manager import CameraManager
from modules.pose_estimator import PoseEstimator
from modules.biomechanics import BiomechanicalAnalyzer
from modules.ergonomics import ErgonomicScorer
from modules.ml_predictor import MLPredictor
from modules.session_manager import SessionManager
from modules.report_generator import ReportGenerator
from modules.data_store import DataStore 
# ─── App Initialization (must be first) ──────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ergo-secure-key-2024')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB

# CORS and SocketIO initialization (after app is created)
CORS(app, resources={r"/api/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading',
                    ping_timeout=60, ping_interval=25)

# ─── Logging Setup ──────────────────────────────────────────────────────────
# Create logs directory if it doesn't exist
Path('logs').mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler('logs/server.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('ErgoServer')

# ─── Module Initialization ───────────────────────────────────────────────────
camera_manager   = CameraManager()
pose_estimator   = PoseEstimator()
biomech_analyzer = BiomechanicalAnalyzer()
ergo_scorer      = ErgonomicScorer()
ml_predictor     = MLPredictor()
session_manager  = SessionManager()
report_generator = ReportGenerator()


# ─── State ───────────────────────────────────────────────────────────────────
system_state = {
    "running":          False,
    "cameras_active":   0,
    "camera_mode":      "none",   # single / dual / multi
    "current_session":  None,
    "frame_count":      0,
    "fps":              0.0,
    "start_time":       None,
}

# ─── Real-Time Processing Loop ────────────────────────────────────────────────
def processing_loop():
    """Main loop: capture → pose → biomech → RULA/REBA → ML → broadcast."""
    fps_counter, fps_time = 0, time.time()

    while system_state["running"]:
        try:
            frames = camera_manager.capture_frames()
            if not frames:
                time.sleep(0.033)
                continue

            # Pose estimation (adapt to camera count)
            poses = pose_estimator.estimate(frames)
            if not poses:
                continue

            # Fused 3-D skeleton
            skeleton = pose_estimator.fuse_multi_view(poses, len(frames))

            # Biomechanical analysis
            joint_angles = biomech_analyzer.compute_angles(skeleton)

            # Ergonomic scores
            rula = ergo_scorer.compute_rula(joint_angles)
            reba = ergo_scorer.compute_reba(joint_angles)

            # ML prediction + anomaly detection
            ml_result = ml_predictor.predict(joint_angles)

            # Build unified payload
            payload = {
                "timestamp":    datetime.now().isoformat(),
                "frame_count":  system_state["frame_count"],
                "camera_mode":  system_state["camera_mode"],
                "skeleton":     skeleton,
                "joint_angles": joint_angles,
                "rula":         rula,
                "reba":         reba,
                "ml":           ml_result,
                "risk_level":   ml_result.get("risk_level", "unknown"),
            }

            # Persist to session CSV
            if system_state["current_session"]:
                session_manager.record(system_state["current_session"], payload)

            # Push to in-memory store
            data_store.push(payload)

            # Broadcast via WebSocket
            socketio.emit('frame_data', payload)

            # FPS tracking
            system_state["frame_count"] += 1
            fps_counter += 1
            now = time.time()
            if now - fps_time >= 1.0:
                system_state["fps"] = round(fps_counter / (now - fps_time), 1)
                fps_counter, fps_time = 0, now

        except Exception as exc:
            logger.error(f"Processing loop error: {exc}", exc_info=True)
            time.sleep(0.1)


# ═══════════════════════════════════════════════════════════════════════════
#  ROUTES – Pages (VERSION SIMPLIFIÉE QUI FONCTIONNE À COUP SÛR)
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/')
def dashboard():
    return render_template('dashboard.html', title="Ergo Dashboard")

@app.route('/cameras')
def cameras_page():
    return render_template('cameras.html', title="Camera Status")

@app.route('/RULA')
def RULA_page():
    return render_template('RULA.html', title="RULA")

@app.route('/reba')
def reba_page():
    return render_template('reba.html', title="REBA")

@app.route('/skeleton3d')
def skeleton3d_page():
    return render_template('skeleton3d.html', title="3D Skeleton View")

@app.route('/sessions')
def sessions_page():
    return render_template('sessions.html', title="Sessions")

@app.route('/reports')
def reports_page():
    return render_template('reports.html', title="PDF Reports")

# ═══════════════════════════════════════════════════════════════════════════
#  API – System Control
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/system/status', methods=['GET'])
def system_status():
    camera_info = camera_manager.get_status()
    return jsonify({
        "status":        "ok",
        "running":       system_state["running"],
        "cameras":       camera_info,
        "camera_mode":   system_state["camera_mode"],
        "fps":           system_state["fps"],
        "frame_count":   system_state["frame_count"],
        "session":       system_state["current_session"],
        "uptime_sec":    round(time.time() - system_state["start_time"], 1)
                         if system_state["start_time"] else 0,
        "timestamp":     datetime.now().isoformat(),
    })


@app.route('/api/system/start', methods=['POST'])
def start_system():
    if system_state["running"]:
        return jsonify({"status": "already_running"}), 200

    # Detect cameras
    detected = camera_manager.detect_and_connect()
    n = len(detected)
    if n == 0:
        return jsonify({"status": "error", "message": "No cameras detected"}), 400

    system_state["cameras_active"] = n
    system_state["camera_mode"]    = {1: "single", 2: "dual"}.get(n, "multi")
    system_state["running"]        = True
    system_state["start_time"]     = time.time()
    system_state["frame_count"]    = 0

    # New session
    sid = session_manager.create()
    system_state["current_session"] = sid

    # Start processing thread
    t = threading.Thread(target=processing_loop, daemon=True)
    t.start()

    logger.info(f"System started | cameras={n} | mode={system_state['camera_mode']} | session={sid}")
    return jsonify({"status": "started", "cameras": n,
                    "mode": system_state["camera_mode"], "session_id": sid})


@app.route('/api/system/stop', methods=['POST'])
def stop_system():
    system_state["running"] = False
    camera_manager.release_all()

    sid = system_state["current_session"]
    system_state["current_session"] = None

    logger.info(f"System stopped | session={sid}")
    return jsonify({"status": "stopped", "session_id": sid})


# ═══════════════════════════════════════════════════════════════════════════
#  API – Cameras
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/cameras', methods=['GET'])
def get_cameras():
    return jsonify(camera_manager.get_status())

@app.route('/api/cameras/detect', methods=['POST'])
def detect_cameras():
    detected = camera_manager.detect_and_connect()
    return jsonify({"detected": len(detected), "cameras": detected})


# ═══════════════════════════════════════════════════════════════════════════
#  API – Ergonomic Scores
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/ergonomics/current', methods=['GET'])
def get_current_scores():
    latest = data_store.get_latest()
    if not latest:
        return jsonify({"status": "no_data"}), 204
    return jsonify(latest)

@app.route('/api/ergonomics/history', methods=['GET'])
def get_score_history():
    limit = request.args.get('limit', 100, type=int)
    return jsonify(data_store.get_history(limit=limit))

@app.route('/api/ergonomics/RULA', methods=['GET'])
def get_RULA_details():
    return jsonify(ergo_scorer.get_RULA_breakdown())

@app.route('/api/ergonomics/reba', methods=['GET'])
def get_reba_details():
    return jsonify(ergo_scorer.get_reba_breakdown())


# ═══════════════════════════════════════════════════════════════════════════
#  API – ML Predictions
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/ml/prediction', methods=['GET'])
def get_ml_prediction():
    return jsonify(ml_predictor.get_latest_prediction())

@app.route('/api/ml/shap', methods=['GET'])
def get_shap_values():
    return jsonify(ml_predictor.get_shap_explanation())

@app.route('/api/ml/anomalies', methods=['GET'])
def get_anomalies():
    limit = request.args.get('limit', 20, type=int)
    return jsonify(ml_predictor.get_anomalies(limit=limit))


# ═══════════════════════════════════════════════════════════════════════════
#  API – Sessions & Reports
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    return jsonify(session_manager.list_sessions())

@app.route('/api/sessions/<session_id>', methods=['GET'])
def get_session(session_id):
    data = session_manager.load(session_id)
    if data is None:
        return jsonify({"error": "Session not found"}), 404
    return jsonify(data)

@app.route('/api/sessions/<session_id>/export', methods=['GET'])
def export_session_csv(session_id):
    path = session_manager.get_csv_path(session_id)
    if not path or not Path(path).exists():
        return jsonify({"error": "Session file not found"}), 404
    return send_file(path, mimetype='text/csv',
                     as_attachment=True,
                     download_name=f"session_{session_id}.csv")

@app.route('/api/reports/generate/<session_id>', methods=['POST'])
def generate_report(session_id):
    try:
        pdf_path = report_generator.generate(session_id)
        return jsonify({"status": "ok", "path": pdf_path,
                        "download_url": f"/api/reports/download/{session_id}"})
    except Exception as exc:
        logger.error(f"Report generation failed: {exc}")
        return jsonify({"error": str(exc)}), 500

@app.route('/api/reports/download/<session_id>', methods=['GET'])
def download_report(session_id):
    path = report_generator.get_pdf_path(session_id)
    if not Path(path).exists():
        return jsonify({"error": "Report not found"}), 404
    return send_file(path, mimetype='application/pdf',
                     as_attachment=True,
                     download_name=f"ergo_report_{session_id}.pdf")


# ═══════════════════════════════════════════════════════════════════════════
#  API – Analytics
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/analytics/summary', methods=['GET'])
def analytics_summary():
    session_id = request.args.get('session_id', system_state["current_session"])
    if not session_id:
        return jsonify({"error": "No active session"}), 400
    stats = session_manager.compute_stats(session_id)
    return jsonify(stats)

@app.route('/api/analytics/joints', methods=['GET'])
def joint_stats():
    return jsonify(data_store.get_joint_statistics())


# ═══════════════════════════════════════════════════════════════════════════
#  WebSocket Events
# ═══════════════════════════════════════════════════════════════════════════

@socketio.on('connect')
def on_connect():
    logger.info(f"WebSocket client connected: {request.sid}")
    emit('system_state', system_state)

@socketio.on('disconnect')
def on_disconnect():
    logger.info(f"WebSocket client disconnected: {request.sid}")

@socketio.on('request_status')
def on_request_status():
    emit('system_state', system_state)

@socketio.on('ping')
def on_ping():
    emit('pong', {"timestamp": datetime.now().isoformat()})


# ═══════════════════════════════════════════════════════════════════════════
#  Health Check
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()}), 200

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "endpoint_not_found"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "internal_server_error"}), 500


# ═══════════════════════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'false').lower() == 'true'

    logger.info("=" * 60)
    logger.info("  ERGO AI SYSTEM - Starting Server")
    logger.info(f"  URL : http://{host}:{port}")
    logger.info(f"  Mode: {'DEBUG' if debug else 'PRODUCTION'}")
    logger.info("=" * 60)

    socketio.run(app, host=host, port=port, debug=debug, use_reloader=False)