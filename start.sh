#!/bin/bash
# ============================================================
# start.sh – Démarrage Ergo AI System sur Ubuntu PC
# ============================================================
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$DIR/.venv"

echo "============================================"
echo "  ERGO AI SYSTEM – Ubuntu PC"
echo "  Répertoire : $DIR"
echo "============================================"

# Création des dossiers nécessaires
mkdir -p logs data/sessions data/reports data/models

# Activation de l'environnement virtuel si présent
if [ -d "$VENV" ]; then
    source "$VENV/bin/activate"
    echo "[✓] Venv activé"
fi

# Vérification des dépendances
python3 -c "import flask, flask_socketio, cv2, mediapipe" 2>/dev/null || {
    echo ""
    echo "[!] Dépendances manquantes. Lancez d'abord :"
    echo "    pip install -r requirements.txt"
    echo ""
    exit 1
}

# Vérification caméra(s)
echo "[→] Vérification des webcams..."
python3 -c "
import cv2
found=[]
for i in range(6):
    c=cv2.VideoCapture(i)
    if c.isOpened():
        ret,_=c.read()
        if ret: found.append(i)
    c.release()
print(f'[✓] Webcams trouvées aux indices : {found}' if found else '[!] Aucune webcam détectée')
"

# Démarrage
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-5000}"
export DEBUG="${DEBUG:-false}"

echo "[→] Démarrage du serveur Flask sur $HOST:$PORT ..."
echo "[✓] Dashboard : http://localhost:$PORT"
echo "============================================"

python3 "$DIR/app.py"