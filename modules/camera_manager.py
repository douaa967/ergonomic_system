
"""
Camera Manager - Gestion des caméras pour le système ergonomique
"""

import cv2
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = logging.getLogger('CameraManager')


class CameraManager:
    """Gère les caméras et la capture d'images"""
    
    def __init__(self):
        self.cameras = {}
        self.active_cameras = []
        self.simulation_mode = True  # Mode simulation par défaut
        
        # Caméras simulées pour le test
        self.simulated_cameras = {
            0: {"id": 0, "name": "Front Camera", "connected": True, "simulated": True},
            1: {"id": 1, "name": "Left Camera", "connected": True, "simulated": True},
            2: {"id": 2, "name": "Right Camera", "connected": True, "simulated": True}
        }
        
        logger.info("CameraManager initialisé (mode simulation actif)")
    
    def detect_and_connect(self) -> List[Dict]:
        """
        Détecte et connecte les caméras disponibles
        
        Returns:
            Liste des caméras connectées
        """
        detected = []
        
        # En mode simulation, retourne les caméras simulées
        if self.simulation_mode:
            for cam_id, cam_info in self.simulated_cameras.items():
                detected.append(cam_info.copy())
                self.cameras[cam_id] = cam_info
                self.active_cameras.append(cam_id)
            logger.info(f"Mode simulation: {len(detected)} caméras détectées")
            return detected
        
        # Mode réel - tentative de connexion aux caméras physiques
        for i in range(4):  # Test des indices 0-3
            try:
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    camera_info = {
                        "id": i,
                        "name": f"Camera {i}",
                        "connected": True,
                        "simulated": False
                    }
                    detected.append(camera_info)
                    self.cameras[i] = {"cap": cap, "info": camera_info}
                    self.active_cameras.append(i)
                    cap.release()
            except Exception as e:
                logger.debug(f"Camera {i} non disponible: {e}")
        
        logger.info(f"{len(detected)} caméras physiques détectées")
        return detected
    
    def capture_frames(self) -> List[Optional[Any]]:
        """
        Capture les frames des caméras actives
        
        Returns:
            Liste des frames capturées
        """
        frames = []
        
        if self.simulation_mode:
            # Retourne None pour indiquer le mode simulation
            # Le pose_estimator utilisera des données synthétiques
            return []
        
        # Mode réel - capture réelle
        for cam_id in self.active_cameras:
            if cam_id in self.cameras and "cap" in self.cameras[cam_id]:
                cap = self.cameras[cam_id]["cap"]
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
                else:
                    frames.append(None)
        
        return frames
    
    def get_status(self) -> Dict[str, Any]:
        """
        Retourne le statut de toutes les caméras
        
        Returns:
            Dictionnaire contenant le statut des caméras
        """
        status = {
            "simulation_mode": self.simulation_mode,
            "active_cameras": len(self.active_cameras),
            "cameras": []
        }
        
        if self.simulation_mode:
            for cam_id, cam_info in self.simulated_cameras.items():
                status["cameras"].append({
                    "id": cam_id,
                    "name": cam_info["name"],
                    "connected": cam_info["connected"],
                    "simulated": True
                })
        else:
            for cam_id in self.active_cameras:
                if cam_id in self.cameras:
                    cam_info = self.cameras[cam_id]["info"]
                    status["cameras"].append({
                        "id": cam_id,
                        "name": cam_info["name"],
                        "connected": True,
                        "simulated": False
                    })
        
        return status
    
    def release_all(self):
        """Libère toutes les caméras"""
        for cam_id, cam_data in self.cameras.items():
            if "cap" in cam_data:
                cam_data["cap"].release()
        
        self.cameras.clear()
        self.active_cameras.clear()
        logger.info("Toutes les caméras ont été libérées")
    
    def set_simulation_mode(self, enabled: bool = True):
        """Active ou désactive le mode simulation"""
        self.simulation_mode = enabled
        logger.info(f"Mode simulation: {'activé' if enabled else 'désactivé'}")
