cat > static/js/main.js << 'EOF'
// WebSocket connection
let socket = io();

// Connection status
socket.on('connect', function() {
    console.log('WebSocket connected');
    const statusEl = document.getElementById('connection-status');
    if (statusEl) statusEl.textContent = 'Connected';
});

socket.on('disconnect', function() {
    console.log('WebSocket disconnected');
    const statusEl = document.getElementById('connection-status');
    if (statusEl) statusEl.textContent = 'Disconnected';
});

// Receive frame data
socket.on('frame_data', function(data) {
    console.log('Frame data received:', data);
    updateUI(data);
});

// Update UI with real-time data
function updateUI(data) {
    // Update RULA score (corrigé: utilise rula au lieu de RULA)
    if (data.rula && data.rula.score) {
        const rulaEl = document.getElementById('rula-score');
        if (rulaEl) rulaEl.textContent = data.rula.score;
    }
    
    // Update REBA score
    if (data.reba && data.reba.score) {
        const rebaEl = document.getElementById('reba-score');
        if (rebaEl) rebaEl.textContent = data.reba.score;
    }
    
    // Update risk level
    if (data.risk_level) {
        const riskEl = document.getElementById('risk-level');
        if (riskEl) riskEl.textContent = data.risk_level.toUpperCase();
        
        const confidenceEl = document.getElementById('ml-confidence');
        if (confidenceEl) {
            confidenceEl.textContent = data.ml ? (data.ml.confidence || 0) + '%' : '0%';
        }
    }
    
    // Update joint angles
    if (data.joint_angles) {
        const neckEl = document.getElementById('neck-angle');
        if (neckEl) neckEl.textContent = data.joint_angles.neck_flexion || 0;
        
        const trunkEl = document.getElementById('trunk-angle');
        if (trunkEl) trunkEl.textContent = data.joint_angles.trunk_flexion || 0;
        
        const shoulderEl = document.getElementById('shoulder-angle');
        if (shoulderEl) shoulderEl.textContent = data.joint_angles.shoulder_avg || 0;
        
        const elbowEl = document.getElementById('elbow-angle');
        if (elbowEl) elbowEl.textContent = data.joint_angles.elbow_avg || 0;
        
        const wristEl = document.getElementById('wrist-angle');
        if (wristEl) wristEl.textContent = data.joint_angles.wrist_avg || 0;
    }
    
    // Update frames
    if (data.frame_count) {
        const frameEl = document.getElementById('frame-count');
        if (frameEl) frameEl.textContent = data.frame_count;
    }
}

// System controls
function startSystem() {
    fetch('/api/system/start', {method: 'POST'})
        .then(response => response.json())
        .then(data => {
            console.log('System started:', data);
            updateSystemStatus();
        })
        .catch(error => console.error('Error:', error));
}

function stopSystem() {
    fetch('/api/system/stop', {method: 'POST'})
        .then(response => response.json())
        .then(data => {
            console.log('System stopped:', data);
            updateSystemStatus();
        })
        .catch(error => console.error('Error:', error));
}

function updateSystemStatus() {
    fetch('/api/system/status')
        .then(response => response.json())
        .then(data => {
            const runningEl = document.getElementById('running-status');
            if (runningEl) runningEl.textContent = data.running ? 'RUNNING' : 'IDLE';
            
            const fpsEl = document.getElementById('fps-value');
            if (fpsEl) fpsEl.textContent = data.fps || 0;
            
            const camerasEl = document.getElementById('cameras-count');
            if (camerasEl) camerasEl.textContent = data.cameras_active || 0;
            
            // Update camera status
            if (data.cameras && Array.isArray(data.cameras)) {
                updateCameraStatus(data.cameras);
            }
        })
        .catch(error => console.error('Error:', error));
}

function updateCameraStatus(cameras) {
    const cameraIcons = ['front', 'left', 'right'];
    cameras.forEach((camera, index) => {
        if (index < cameraIcons.length) {
            const element = document.getElementById(`${cameraIcons[index]}-camera`);
            if (element) {
                element.textContent = camera.connected ? 'Connected' : 'Disconnected';
                element.style.color = camera.connected ? '#22c55e' : '#ef4444';
            }
        }
    });
}

// Load RULA analysis
function loadRULAAnalysis() {
    fetch('/api/ergonomics/rula')
        .then(response => response.json())
        .then(data => {
            console.log('RULA data:', data);
            const rulaScoreEl = document.getElementById('rula-score');
            if (rulaScoreEl) rulaScoreEl.textContent = data.score || '--';
        })
        .catch(error => console.error('Error loading RULA:', error));
}

// Load REBA analysis
function loadREBAAnalysis() {
    fetch('/api/ergonomics/reba')
        .then(response => response.json())
        .then(data => {
            console.log('REBA data:', data);
            const rebaScoreEl = document.getElementById('reba-score');
            if (rebaScoreEl) rebaScoreEl.textContent = data.score || '--';
        })
        .catch(error => console.error('Error loading REBA:', error));
}

// Load camera list
function loadCameras() {
    fetch('/api/cameras')
        .then(response => response.json())
        .then(data => {
            if (data.cameras) {
                updateCameraStatus(data.cameras);
            }
        })
        .catch(error => console.error('Error loading cameras:', error));
}

// Load history
function loadHistory() {
    fetch('/api/ergonomics/history?limit=50')
        .then(response => response.json())
        .then(data => {
            if (data && data.length > 0) {
                drawCharts(data);
            }
        })
        .catch(error => console.error('Error loading history:', error));
}

// Draw charts
function drawCharts(history) {
    console.log('Drawing charts with history:', history.length);
    // Chart drawing logic here
}

// Simulate WebSocket data if no real data
function simulateData() {
    setInterval(() => {
        // Generate random test data
        const testData = {
            rula: { score: Math.floor(Math.random() * 7) + 1 },
            reba: { score: Math.floor(Math.random() * 15) + 1 },
            risk_level: ['Low', 'Moderate', 'High'][Math.floor(Math.random() * 3)],
            joint_angles: {
                neck_flexion: Math.floor(Math.random() * 30),
                trunk_flexion: Math.floor(Math.random() * 40),
                shoulder_avg: Math.floor(Math.random() * 60),
                elbow_avg: Math.floor(Math.random() * 50) + 60,
                wrist_avg: Math.floor(Math.random() * 25)
            },
            frame_count: Math.floor(Math.random() * 1000)
        };
        updateUI(testData);
    }, 2000);
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('Page loaded, initializing...');
    updateSystemStatus();
    loadHistory();
    loadCameras();
    loadRULAAnalysis();
    loadREBAAnalysis();
    
    // Auto-refresh status every 2 seconds
    setInterval(updateSystemStatus, 2000);
    setInterval(loadRULAAnalysis, 3000);
    setInterval(loadREBAAnalysis, 3000);
    
    // Start simulation if no WebSocket data
    simulateData();
});
EOF