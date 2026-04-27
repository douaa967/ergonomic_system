import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import mediapipe as mp

@dataclass
class Skeleton3D:
    """Structure pour le squelette 3D"""
    vertices: np.ndarray  # Points 3D (N, 3)
    edges: List[Tuple[int, int]]  # Connexions
    colors: List[str]  # Couleurs par point

class Pose3DVisualizer:
    """Visualisation 3D du squelette à partir des caméras OAK-D Lite"""
    
    # Connexions du squelette MediaPipe
    SKELETON_CONNECTIONS = [
        # Tête
        (mp.solutions.pose.PoseLandmark.NOSE, mp.solutions.pose.PoseLandmark.LEFT_EYE),
        (mp.solutions.pose.PoseLandmark.NOSE, mp.solutions.pose.PoseLandmark.RIGHT_EYE),
        (mp.solutions.pose.PoseLandmark.LEFT_EYE, mp.solutions.pose.PoseLandmark.LEFT_EAR),
        (mp.solutions.pose.PoseLandmark.RIGHT_EYE, mp.solutions.pose.PoseLandmark.RIGHT_EAR),
        
        # Haut du corps
        (mp.solutions.pose.PoseLandmark.LEFT_SHOULDER, mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER),
        (mp.solutions.pose.PoseLandmark.LEFT_SHOULDER, mp.solutions.pose.PoseLandmark.LEFT_ELBOW),
        (mp.solutions.pose.PoseLandmark.LEFT_ELBOW, mp.solutions.pose.PoseLandmark.LEFT_WRIST),
        (mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER, mp.solutions.pose.PoseLandmark.RIGHT_ELBOW),
        (mp.solutions.pose.PoseLandmark.RIGHT_ELBOW, mp.solutions.pose.PoseLandmark.RIGHT_WRIST),
        
        # Torse
        (mp.solutions.pose.PoseLandmark.LEFT_SHOULDER, mp.solutions.pose.PoseLandmark.LEFT_HIP),
        (mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER, mp.solutions.pose.PoseLandmark.RIGHT_HIP),
        (mp.solutions.pose.PoseLandmark.LEFT_HIP, mp.solutions.pose.PoseLandmark.RIGHT_HIP),
        
        # Jambes
        (mp.solutions.pose.PoseLandmark.LEFT_HIP, mp.solutions.pose.PoseLandmark.LEFT_KNEE),
        (mp.solutions.pose.PoseLandmark.LEFT_KNEE, mp.solutions.pose.PoseLandmark.LEFT_ANKLE),
        (mp.solutions.pose.PoseLandmark.RIGHT_HIP, mp.solutions.pose.PoseLandmark.RIGHT_KNEE),
        (mp.solutions.pose.PoseLandmark.RIGHT_KNEE, mp.solutions.pose.PoseLandmark.RIGHT_ANKLE),
        
        # Pieds
        (mp.solutions.pose.PoseLandmark.LEFT_ANKLE, mp.solutions.pose.PoseLandmark.LEFT_HEEL),
        (mp.solutions.pose.PoseLandmark.LEFT_HEEL, mp.solutions.pose.PoseLandmark.LEFT_FOOT_INDEX),
        (mp.solutions.pose.PoseLandmark.RIGHT_ANKLE, mp.solutions.pose.PoseLandmark.RIGHT_HEEL),
        (mp.solutions.pose.PoseLandmark.RIGHT_HEEL, mp.solutions.pose.PoseLandmark.RIGHT_FOOT_INDEX),
    ]
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.fig = None
        self.current_landmarks_3d = None
        
    def extract_3d_landmarks(self, pose_landmarks, image_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """Extrait les landmarks 3D à partir des données MediaPipe"""
        if not pose_landmarks:
            return None
            
        h, w = image_shape[:2]
        landmarks_3d = []
        
        for landmark in pose_landmarks.landmark:
            # MediaPipe donne des coordonnées 3D normalisées
            x = (landmark.x - 0.5) * 2  # Centrer
            y = -(landmark.y - 0.5) * 2  # Inverser Y
            z = landmark.z * 2  # Profondeur relative
            
            landmarks_3d.append([x, y, z])
            
        return np.array(landmarks_3d)
    
    def create_3d_skeleton(self, landmarks_3d: np.ndarray) -> Skeleton3D:
        """Crée un squelette 3D à partir des landmarks"""
        if landmarks_3d is None:
            return None
            
        # Récupérer les connexions valides
        edges = []
        colors = []
        
        for connection in self.SKELETON_CONNECTIONS:
            idx1, idx2 = connection
            if idx1 < len(landmarks_3d) and idx2 < len(landmarks_3d):
                edges.append((idx1, idx2))
                
        # Couleurs par partie du corps
        colors = ['blue'] * len(landmarks_3d)
        
        # Colorier selon la partie du corps
        for i in range(len(landmarks_3d)):
            if i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:  # Tête
                colors[i] = 'red'
            elif i in [11, 12, 13, 14, 15, 16]:  # Bras
                colors[i] = 'green'
            elif i in [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]:  # Jambes
                colors[i] = 'orange'
            else:  # Torse
                colors[i] = 'purple'
                
        return Skeleton3D(
            vertices=landmarks_3d,
            edges=edges,
            colors=colors
        )
    
    def update_plotly_figure(self, skeleton_3d: Skeleton3D, camera_positions: Dict = None):
        """Met à jour la figure Plotly 3D"""
        if skeleton_3d is None or skeleton_3d.vertices is None:
            return self.create_empty_figure()
            
        # Créer la figure 3D
        fig = go.Figure()
        
        # Ajouter les points 3D
        fig.add_trace(go.Scatter3d(
            x=skeleton_3d.vertices[:, 0],
            y=skeleton_3d.vertices[:, 1],
            z=skeleton_3d.vertices[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=skeleton_3d.colors,
                opacity=0.8,
                symbol='circle'
            ),
            name='Points clés',
            text=[f"Point {i}" for i in range(len(skeleton_3d.vertices))],
            hoverinfo='text'
        ))
        
        # Ajouter les connexions (lignes)
        for edge in skeleton_3d.edges:
            start = skeleton_3d.vertices[edge[0]]
            end = skeleton_3d.vertices[edge[1]]
            
            fig.add_trace(go.Scatter3d(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                z=[start[2], end[2]],
                mode='lines',
                line=dict(color='cyan', width=3),
                showlegend=False,
                hoverinfo='none'
            ))
        
        # Ajouter les positions des caméras
        if camera_positions:
            cam_x, cam_y, cam_z = [], [], []
            cam_names = []
            
            for name, pos in camera_positions.items():
                cam_x.append(pos[0])
                cam_y.append(pos[1])
                cam_z.append(pos[2])
                cam_names.append(name)
                
            fig.add_trace(go.Scatter3d(
                x=cam_x,
                y=cam_y,
                z=cam_z,
                mode='markers+text',
                marker=dict(size=10, color='red', symbol='camera'),
                text=cam_names,
                textposition='top center',
                name='Caméras',
                hoverinfo='text'
            ))
        
        # Configuration de la scène
        fig.update_layout(
            title={
                'text': '🦴 Visualisation 3D du Squelette',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'family': 'Arial Black'}
            },
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5),
                    up=dict(x=0, y=1, z=0)
                ),
                aspectmode='data',
                bgcolor='black'
            ),
            paper_bgcolor='black',
            plot_bgcolor='black',
            font=dict(color='white'),
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(0,0,0,0.7)',
                font=dict(color='white')
            ),
            margin=dict(l=0, r=0, t=50, b=0)
        )
        
        return fig
    
    def create_empty_figure(self):
        """Crée une figure vide avec message"""
        fig = go.Figure()
        
        fig.add_annotation(
            text="🔄 En attente des données de pose...<br>Placez-vous devant la caméra",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16, color="gray"),
            align="center"
        )
        
        fig.update_layout(
            title="Visualisation 3D - Squelette",
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y", 
                zaxis_title="Z",
                bgcolor="black"
            ),
            paper_bgcolor="black",
            plot_bgcolor="black",
            height=600
        )
        
        return fig
        
    def create_multi_view_figure(self, 
                                  front_skeleton: Optional[Skeleton3D],
                                  left_skeleton: Optional[Skeleton3D],
                                  right_skeleton: Optional[Skeleton3D]) -> go.Figure:
        """Crée une figure multi-vues (3 caméras)"""
        
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{'type': 'scene'}, {'type': 'scene'}],
                   [{'type': 'scene'}, None]],
            subplot_titles=('Vue 3D Principale', 'Vue de Dessus', 'Vue Latérale'),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # Vue 3D principale
        if front_skeleton:
            self._add_skeleton_to_subplot(fig, front_skeleton, 1, 1, 'rgb(0,255,0)')
            
        # Vue de dessus (projection XZ)
        if front_skeleton:
            fig.add_trace(go.Scatter3d(
                x=front_skeleton.vertices[:, 0],
                y=front_skeleton.vertices[:, 2],
                z=[0] * len(front_skeleton.vertices),
                mode='markers+lines',
                marker=dict(size=3, color='cyan'),
                line=dict(color='cyan', width=2),
                name='Vue dessus'
            ), row=1, col=2)
            
        # Vue latérale (projection YZ)
        if left_skeleton:
            fig.add_trace(go.Scatter3d(
                x=[0] * len(left_skeleton.vertices),
                y=left_skeleton.vertices[:, 1],
                z=left_skeleton.vertices[:, 2],
                mode='markers+lines',
                marker=dict(size=3, color='yellow'),
                line=dict(color='yellow', width=2),
                name='Vue latérale'
            ), row=2, col=1)
            
        fig.update_layout(
            title="Visualisation Multi-Caméras 3D",
            height=800,
            showlegend=True,
            paper_bgcolor='black'
        )
        
        return fig
    
    def _add_skeleton_to_subplot(self, fig, skeleton: Skeleton3D, row: int, col: int, color: str):
        """Ajoute un squelette à un subplot"""
        # Points
        fig.add_trace(go.Scatter3d(
            x=skeleton.vertices[:, 0],
            y=skeleton.vertices[:, 1],
            z=skeleton.vertices[:, 2],
            mode='markers',
            marker=dict(size=4, color=color),
            name='Points',
            showlegend=False
        ), row=row, col=col)
        
        # Connexions
        for edge in skeleton.edges:
            start = skeleton.vertices[edge[0]]
            end = skeleton.vertices[edge[1]]
            fig.add_trace(go.Scatter3d(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                z=[start[2], end[2]],
                mode='lines',
                line=dict(color=color, width=2),
                showlegend=False,
                hoverinfo='none'
            ), row=row, col=col)

class DepthVisualizer:
    """Visualisation de la profondeur 3D à partir des caméras OAK-D Lite"""
    
    def __init__(self):
        self.point_clouds = {}
        
    def depth_to_point_cloud(self, depth_frame: np.ndarray, camera_intrinsics: Dict) -> np.ndarray:
        """Convertit une carte de profondeur en nuage de points 3D"""
        if depth_frame is None:
            return None
            
        h, w = depth_frame.shape
        fx = camera_intrinsics.get('fx', 500)
        fy = camera_intrinsics.get('fy', 500)
        cx = camera_intrinsics.get('cx', w/2)
        cy = camera_intrinsics.get('cy', h/2)
        
        # Créer les coordonnées
        y, x = np.indices((h, w))
        
        # Convertir en 3D
        z = depth_frame.astype(np.float32) / 1000.0  # Convertir en mètres
        x3d = (x - cx) * z / fx
        y3d = (y - cy) * z / fy
        
        # Filtrer les points valides
        valid = (z > 0) & (z < 5)  # Entre 0 et 5 mètres
        
        points = np.stack([x3d[valid], y3d[valid], z[valid]], axis=-1)
        
        # Sous-échantillonner pour performance
        if len(points) > 10000:
            indices = np.random.choice(len(points), 10000, replace=False)
            points = points[indices]
            
        return points
    
    def create_point_cloud_figure(self, point_clouds: Dict[str, np.ndarray]) -> go.Figure:
        """Crée une figure avec les nuages de points 3D"""
        fig = go.Figure()
        
        colors = {'front': 'blue', 'left': 'green', 'right': 'red'}
        
        for cam_name, points in point_clouds.items():
            if points is not None and len(points) > 0:
                fig.add_trace(go.Scatter3d(
                    x=points[:, 0],
                    y=points[:, 1],
                    z=points[:, 2],
                    mode='markers',
                    marker=dict(
                        size=1,
                        color=colors.get(cam_name, 'white'),
                        opacity=0.5
                    ),
                    name=f'Nuage {cam_name}'
                ))
        
        fig.update_layout(
            title="Nuage de points 3D - Caméras OAK-D Lite",
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='data'
            ),
            height=600,
            paper_bgcolor='black',
            plot_bgcolor='black'
        )
        
        return fig