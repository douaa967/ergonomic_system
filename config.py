"""config.py – Configuration Ubuntu PC (sans Jetson)."""
import os

class Config:
    # Serveur
    HOST       = os.environ.get("HOST", "0.0.0.0")
    PORT       = int(os.environ.get("PORT", 5000))
    DEBUG      = os.environ.get("DEBUG", "false").lower() == "true"
    SECRET_KEY = os.environ.get("SECRET_KEY", "ergo-ubuntu-pc-2024")

    # Caméras USB (OpenCV)
    CAM_MAX_CAMS   = 3      # nombre max de webcams à utiliser
    CAM_MAX_INDEX  = 6      # indices à scanner : 0…5
    CAM_WIDTH      = 640
    CAM_HEIGHT     = 480
    CAM_FPS        = 30

    # Pose MediaPipe
    DET_CONFIDENCE = 0.5
    TRK_CONFIDENCE = 0.5
    MODEL_COMPLEXITY = 1    # 0=rapide, 1=équilibré, 2=précis

    # Ergonomie
    RULA_MAX = 7
    REBA_MAX = 12

    # Stockage
    SESSION_DIR = "data/sessions"
    REPORT_DIR  = "data/reports"
    MODEL_DIR   = "data/models"
    LOG_DIR     = "logs"

    # Temps réel
    RING_BUFFER = 500