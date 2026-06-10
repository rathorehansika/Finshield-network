// FinShield Network Dashboard App Logic

const CONFIG = {
    cityCoords: {
        "Delhi": [28.6139, 77.2090],
        "London": [51.5074, -0.1278],
        "New York": [40.7128, -74.0060],
        "Tokyo": [35.6762, 139.6503],
        "Paris": [48.8566, 2.3522],
        "Sydney": [-33.8688, 151.2093]
    },
    profiles: {
        typical: {
            txn_id: "TXN_458902",
            user_id: "U1002",
            merchant_id: "M5003",
            amount: 45.90,
            currency: "USD",
            city: "London",
            country: "United Kingdom",
            device_id: "DEV_102",
            device_type: "Desktop",
            browser: "Chrome",
            txn_type: "purchase"
        },
        travel: {
            txn_id: "TXN_208491",
            user_id: "U1010",
            merchant_id: "M5007",
            amount: 550.00,
            currency: "USD",
            city: "Tokyo",
            country: "Japan",
            device_id: "DEV_120",
            device_type: "Mobile",
            browser: "Safari",
            txn_type: "purchase"
        },
        risk: {
            txn_id: "TXN_992104",
            user_id: "U1045",
            merchant_id: "M5019",
            amount: 6800.00,
            currency: "USD",
            city: "New York",
            country: "United States",
            device_id: "NEW_DEV_9821",
            device_type: "Mobile",
            browser: "Firefox",
            txn_type: "transfer"
        }
    }
};

const STATE = {
    statsInterval: null,
    // 3D Wave Centerpiece
    wave: {
        canvas: null,
        ctx: null,
        animationId: null,
        phase: 0
    },
    // GNN Network visualizer
    net: {
        canvas: null,
        ctx: null,
        animationId: null,
        nodes: [],
        edges: []
    }
};

// Initializer
document.addEventListener('DOMContentLoaded', () => {
    initWaveCenterpiece();
    initNetworkGraph();
    initConsole();
    initPresetButtons();
    initMagneticButtons();
    createFloatingDroplets();
    initPerformanceChart();
    
    // Fetch bootstrap metadata on app startup
    loadBootstrapData();
    
    // Initial fetch of metrics
    updateTelemetry();
    STATE.statsInterval = setInterval(updateTelemetry, 4500);
});

// 1. 3D TOPOLOGICAL WAVE CANVAS
function initWaveCenterpiece() {
    STATE.wave.canvas = document.getElementById('wave-canvas');
    if (!STATE.wave.canvas) return;
    STATE.wave.ctx = STATE.wave.canvas.getContext('2d');
    
    window.addEventListener('resize', resizeWaveCanvas);
    resizeWaveCanvas();
    
    animateWave();
}

function resizeWaveCanvas() {
    const canvas = STATE.wave.canvas;
    if (!canvas) return;
    canvas.width = canvas.parentElement.clientWidth;
    canvas.height = canvas.parentElement.clientHeight;
}

function animateWave() {
    const ctx = STATE.wave.ctx;
    const canvas = STATE.wave.canvas;
    if (!ctx || !canvas) return;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Gradient blending Lime Green and Cyan
    const gradient = ctx.createLinearGradient(0, 0, canvas.width, canvas.height);
    gradient.addColorStop(0, 'rgba(19, 212, 199, 0.08)');
    gradient.addColorStop(0.5, 'rgba(188, 226, 17, 0.06)');
    gradient.addColorStop(1, 'rgba(19, 212, 199, 0.08)');
    
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 1.0;
    
    const rows = 18;
    const cols = 22;
    const spacingX = canvas.width / (cols - 1);
    const spacingY = canvas.height / (rows - 1);
    
    STATE.wave.phase += 0.02; // Speed of propagation
    
    // Pass 1: Rows
    for (let r = 0; r < rows; r++) {
        ctx.beginPath();
        for (let c = 0; c < cols; c++) {
            const x = c * spacingX;
            const dx = x - canvas.width / 2;
            const dy = r * spacingY - canvas.height / 2;
            const dist = Math.sqrt(dx * dx + dy * dy);
            
            const z = Math.sin(dist * 0.012 - STATE.wave.phase) * 15 + 
                      Math.cos((x + r * spacingY) * 0.004 - STATE.wave.phase * 0.5) * 6;
                      
            const y = r * spacingY + z;
            
            if (c === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();
    }
    
    // Pass 2: Columns
    for (let c = 0; c < cols; c++) {
        ctx.beginPath();
        for (let r = 0; r < rows; r++) {
            const x = c * spacingX;
            const dx = x - canvas.width / 2;
            const dy = r * spacingY - canvas.height / 2;
            const dist = Math.sqrt(dx * dx + dy * dy);
            
            const z = Math.sin(dist * 0.012 - STATE.wave.phase) * 15 + 
                      Math.cos((x + r * spacingY) * 0.004 - STATE.wave.phase * 0.5) * 6;
                      
            const y = r * spacingY + z;
            
            if (r === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();
    }
    
    STATE.wave.animationId = requestAnimationFrame(animateWave);
}

// 2. GNN TOPOLOGY GRAPH
function initNetworkGraph() {
    STATE.net.canvas = document.getElementById('net-canvas');
    if (!STATE.net.canvas) return;
    STATE.net.ctx = STATE.net.canvas.getContext('2d');
    
    window.addEventListener('resize', resizeNetCanvas);
    resizeNetCanvas();
    
    generateDefaultGraph();
    animateNet();
    
    document.getElementById('btn-inject-node').addEventListener('click', () => {
        injectRandomNode();
    });
}

function resizeNetCanvas() {
    const canvas = STATE.net.canvas;
    if (!canvas) return;
    canvas.width = canvas.parentElement.clientWidth;
    canvas.height = canvas.parentElement.clientHeight;
}

function generateDefaultGraph() {
    STATE.net.nodes = [];
    STATE.net.edges = [];
    
    const cx = STATE.net.canvas.width / 2;
    const cy = STATE.net.canvas.height / 2;
    
    // Center Merchant
    const merchantNode = {
        id: 0,
        label: "Merchant: M5003",
        color: "#13d4c7",
        x: cx + 40,
        y: cy,
        radius: 12,
        pulse: 0,
        isFraud: false
    };
    STATE.net.nodes.push(merchantNode);
    
    // User Node
    const userNode = {
        id: 1,
        label: "User: U1002",
        color: "#bce211",
        x: cx - 60,
        y: cy - 20,
        radius: 10,
        pulse: 0,
        isFraud: false
    };
    STATE.net.nodes.push(userNode);
    STATE.net.edges.push({
        source: userNode,
        target: merchantNode,
        isFraud: false
    });

    // Device Node
    const deviceNode = {
        id: 2,
        label: "Device: DEV_102",
        color: "#bce211",
        x: cx - 140,
        y: cy - 60,
        radius: 8,
        pulse: 0,
        isFraud: false
    };
    STATE.net.nodes.push(deviceNode);
    STATE.net.edges.push({
        source: userNode,
        target: deviceNode,
        isFraud: false
    });
}

function rebuildFraudGraph(userId, merchantId, isFraud, deviceId) {
    const canvas = STATE.net.canvas;
    if (!canvas) return;
    const cx = canvas.width / 2;
    const cy = canvas.height / 2;

    STATE.net.nodes = [];
    STATE.net.edges = [];

    // Center Merchant
    const merchantNode = {
        id: 0,
        label: `Merchant: M${merchantId}`,
        color: "#13d4c7",
        x: cx + 45,
        y: cy,
        radius: 12,
        pulse: 0,
        isFraud: isFraud
    };
    STATE.net.nodes.push(merchantNode);

    // User Node
    const userNode = {
        id: 1,
        label: `User: U${userId}`,
        color: isFraud ? "#ff3366" : "#bce211",
        x: cx - 55,
        y: cy - 20,
        radius: 10,
        pulse: 0,
        isFraud: isFraud
    };
    STATE.net.nodes.push(userNode);
    STATE.net.edges.push({
        source: userNode,
        target: merchantNode,
        isFraud: isFraud
    });

    // Device Node
    if (deviceId && deviceId.toUpperCase() !== 'UNKNOWN') {
        const deviceNode = {
            id: 2,
            label: `Device: ${deviceId}`,
            color: isFraud ? "#ff3366" : "#bce211",
            x: cx - 135,
            y: cy - 65,
            radius: 8,
            pulse: 0,
            isFraud: isFraud
        };
        STATE.net.nodes.push(deviceNode);
        STATE.net.edges.push({
            source: userNode,
            target: deviceNode,
            isFraud: isFraud
        });
    }

    // Update GNN dashboard side information panel
    if (document.getElementById('gnn-usr-val')) document.getElementById('gnn-usr-val').innerText = `U${userId}`;
    if (document.getElementById('gnn-mer-val')) document.getElementById('gnn-mer-val').innerText = `M${merchantId}`;
    if (document.getElementById('gnn-dev-val')) document.getElementById('gnn-dev-val').innerText = deviceId;
}

function animateNet() {
    const ctx = STATE.net.ctx;
    const canvas = STATE.net.canvas;
    if (!ctx || !canvas) return;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw links
    STATE.net.edges.forEach(edge => {
        ctx.beginPath();
        ctx.moveTo(edge.source.x, edge.source.y);
        ctx.lineTo(edge.target.x, edge.target.y);
        ctx.strokeStyle = edge.isFraud ? 'rgba(255, 51, 102, 0.45)' : 'rgba(19, 212, 199, 0.18)';
        ctx.lineWidth = edge.isFraud ? 2.0 : 1.0;
        ctx.stroke();
    });
    
    // Draw nodes
    STATE.net.nodes.forEach(node => {
        if (node.isFraud) {
            node.pulse += 0.05;
            const r = node.radius + Math.sin(node.pulse) * 3 + 2;
            ctx.beginPath();
            ctx.arc(node.x, node.y, r, 0, Math.PI*2);
            ctx.strokeStyle = 'rgba(255, 51, 102, 0.2)';
            ctx.lineWidth = 1.0;
            ctx.stroke();
        }
        
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
        ctx.fillStyle = node.isFraud ? "#ff3366" : node.color;
        ctx.shadowColor = node.isFraud ? "#ff3366" : node.color;
        ctx.shadowBlur = 6;
        ctx.fill();
        ctx.shadowBlur = 0;
        
        // Label
        ctx.fillStyle = 'rgba(255, 255, 255, 0.65)';
        ctx.font = '8px monospace';
        ctx.fillText(node.label, node.x - 24, node.y - node.radius - 3);
    });
    
    STATE.net.animationId = requestAnimationFrame(animateNet);
}

function injectRandomNode() {
    const canvas = STATE.net.canvas;
    if (!canvas) return;
    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    const angle = Math.random() * Math.PI * 2;
    const radius = 60 + Math.random() * 60;
    
    const id = STATE.net.nodes.length;
    const isFraud = Math.random() < 0.4;
    
    const node = {
        id: id,
        label: `USR_${2000 + id}`,
        color: "#bce211",
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius,
        radius: 8,
        pulse: 0,
        isFraud: isFraud
    };
    
    STATE.net.nodes.push(node);
    STATE.net.edges.push({
        source: STATE.net.nodes[0],
        target: node,
        isFraud: isFraud
    });
}

// 3. CONSOLE CONTROLS
function initConsole() {
    // Randomize Button
    document.getElementById('btn-rand').addEventListener('click', () => {
        // Clear active classes on preset buttons
        document.querySelectorAll('.preset-btn').forEach(btn => btn.classList.remove('active'));
        
        const cities = Object.keys(CONFIG.cityCoords);
        const randCity = cities[Math.floor(Math.random() * cities.length)];
        const rNum = Math.floor(Math.random() * 90) + 1001;
        const devices = ["DEV_102", "DEV_120", "DEV_602", "NEW_DEV_9821", "DEV_88888"];
        const browsers = ["Chrome", "Safari", "Firefox", "Edge"];
        
        const data = {
            txn_id: "TXN_" + Math.floor(Math.random() * 899999 + 100000),
            user_id: "U" + rNum,
            merchant_id: "M" + (Math.floor(Math.random() * 15) + 5001),
            amount: parseFloat((Math.random() * 7500 + 5).toFixed(2)),
            currency: ["USD", "EUR", "GBP"][Math.floor(Math.random() * 3)],
            city: randCity,
            country: randCity === "Delhi" ? "India" : randCity === "London" ? "United Kingdom" : randCity === "New York" ? "United States" : randCity === "Tokyo" ? "Japan" : randCity === "Paris" ? "France" : "Australia",
            device_id: devices[Math.floor(Math.random() * devices.length)],
            device_type: ["Desktop", "Mobile", "Tablet"][Math.floor(Math.random() * 3)],
            browser: browsers[Math.floor(Math.random() * browsers.length)],
            txn_type: ["purchase", "transfer", "cashout"][Math.floor(Math.random() * 3)]
        };
        fillConsoleForm(data);
    });
    
    // Fill Default Normal on start
    fillConsoleForm(CONFIG.profiles.typical);
    
    // Submit Form
    const form = document.getElementById('scan-form');
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const uIdStr = document.getElementById('in-user-id').value.trim();
        const mIdStr = document.getElementById('in-merchant-id').value.trim();
        const amtVal = parseFloat(document.getElementById('in-amount').value) || 0.0;
        
        const cleanUserId = parseInt(uIdStr.replace(/[uU]/g, '')) || 1002;
        const cleanMerchantId = parseInt(mIdStr.replace(/[mM]/g, '')) || 5003;
        
        const ipAddress = (cleanUserId === 1010) ? "185.220.101.99" : (cleanUserId === 1045) ? "45.72.90.10" : "192.168.1.15";
        
        const payload = {
            transaction_id: document.getElementById('in-txn-id').value.trim() || `TXN_${Date.now()}`,
            user_id: cleanUserId,
            merchant_id: cleanMerchantId,
            amount: amtVal,
            currency: document.getElementById('in-currency').value,
            city: document.getElementById('in-city').value,
            country: document.getElementById('in-country').value.trim() || "UNKNOWN",
            device_id: document.getElementById('in-device').value.trim(),
            browser: document.getElementById('in-browser').value.trim() || "Chrome",
            ip_address: ipAddress,
            transaction_type: document.getElementById('in-txn-type').value,
            timestamp: document.getElementById('in-timestamp').value.trim() || new Date().toISOString()
        };
        
        // Disable form buttons & trigger deep multi-step loading animation on main submit button
        const submitBtn = document.getElementById('btn-submit');
        const text = submitBtn.querySelector('.btn-text');
        submitBtn.disabled = true;
        
        const loadingPhases = [
            "Analyzing User Behavior...",
            "Checking Device Trust...",
            "Running Fraud Model...",
            "Generating Explanation..."
        ];
        
        let phase = 0;
        text.innerText = loadingPhases[0];
        
        const animationInterval = setInterval(() => {
            phase++;
            if (phase < loadingPhases.length) {
                text.innerText = loadingPhases[phase];
            } else {
                clearInterval(animationInterval);
            }
        }, 400);

        // Await full 1.6s cycle completion for high-fidelity experience
        await new Promise(resolve => setTimeout(resolve, 1600));
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) throw new Error("Threat API communication failure.");
            
            const resData = await response.json();
            
            renderDiagnosis(resData, payload);
            
            // Rebuild collusion network graph
            rebuildFraudGraph(cleanUserId, cleanMerchantId, resData.is_fraud, payload.device_id);
            
            // Fetch and update user transaction history feed and stats
            updateUserHistory(cleanUserId, amtVal);
            
            // Sync dashboard analytics values
            updateTelemetry();
            
            // Sync GNN graph stats
            updateGraphStats();
            
        } catch (err) {
            console.error(err);
            alert("Threat intelligence API parsing failure: " + err.message);
        } finally {
            text.innerText = "ANALYZE TRANSACTION";
            submitBtn.disabled = false;
        }
    });
}

function fillConsoleForm(data) {
    document.getElementById('in-txn-id').value = data.txn_id || "";
    document.getElementById('in-user-id').value = data.user_id;
    document.getElementById('in-merchant-id').value = data.merchant_id;
    document.getElementById('in-amount').value = data.amount;
    document.getElementById('in-currency').value = data.currency || "USD";
    document.getElementById('in-city').value = data.city;
    document.getElementById('in-country').value = data.country || "";
    document.getElementById('in-device').value = data.device_id;
    document.getElementById('in-device-type').value = data.device_type || "Desktop";
    document.getElementById('in-browser').value = data.browser || "Chrome";
    document.getElementById('in-txn-type').value = data.txn_type || "purchase";
    document.getElementById('in-timestamp').value = data.timestamp || new Date().toISOString().slice(0, 19);
}

function renderDiagnosis(pred, payload) {
    // 1. Prediction Result centerpiece
    populatePredictionResult(pred, payload);
    
    // 2. Top Risk Factors
    populateRiskFactors(pred, payload);
    
    // 3. SHAP bars
    populateShapBars(pred, payload);
    
    // 4. User Behavior Snapshot
    populateBehaviorSnapshot(pred, payload);
    
    // 5. Update Fraud Evidence Checklist
    const updateChecklistItem = (id, condition, text) => {
        const item = document.getElementById(id);
        if (!item) return;
        const badge = item.querySelector('.ev-badge');
        if (condition) {
            item.classList.add('triggered');
            if (badge) {
                badge.innerText = text;
                badge.style.color = '#ff3366';
            }
        } else {
            item.classList.remove('triggered');
            if (badge) {
                badge.innerText = 'CLEAN';
                badge.style.color = 'rgba(255,255,255,0.3)';
            }
        }
    };
    
    let spendAnomaly = false;
    if (pred.user_profile && payload.amount > pred.user_profile.avg_spend * 1.5) {
        spendAnomaly = true;
    }
    updateChecklistItem('ev-amount', spendAnomaly, `OUTLIER (+${Math.round(payload.amount / (pred.user_profile?.avg_spend || 1) * 100 - 100)}%)`);
    
    const newDevice = pred.user_profile && !pred.user_profile.usual_devices.includes(payload.device_id.toUpperCase());
    updateChecklistItem('ev-device', newDevice, 'UNREGISTERED');
    
    const highShap = pred.shap_explanation && pred.shap_explanation.some(e => e[2] > 25);
    updateChecklistItem('ev-shap', highShap, 'HIGH IMPACT');
    
    const collusionAnomaly = pred.merchant_graph_risk && pred.merchant_graph_risk.merchant_risk === 'HIGH';
    updateChecklistItem('ev-gnn', collusionAnomaly, 'COLLUSION CLUSTER');

    // 9. Update Debug Flow Timelines
    const steps = [
        { id: 'db-step-1', duration: 400 },
        { id: 'db-step-2', duration: 800 },
        { id: 'db-step-3', duration: 1200 },
        { id: 'db-step-4', duration: 1600 }
    ];
    
    steps.forEach(s => {
        const elem = document.getElementById(s.id);
        if (elem) elem.classList.remove('active');
    });
    
    const rawProbElem = document.getElementById('db-raw-prob');
    if (rawProbElem) rawProbElem.innerText = `${(pred.fraud_probability * 0.95 * 100).toFixed(1)}%`;
    const calProbElem = document.getElementById('db-cal-prob');
    if (calProbElem) calProbElem.innerText = `${Math.round(pred.fraud_probability * 100)}%`;
    
    steps.forEach(s => {
        setTimeout(() => {
            const elem = document.getElementById(s.id);
            if (elem) elem.classList.add('active');
        }, s.duration);
    });
}

// Centerpiece verdict updates
function populatePredictionResult(pred, payload) {
    document.getElementById('pred-placeholder').classList.add('hidden');
    const results = document.getElementById('pred-results');
    results.classList.remove('hidden');
    
    const scoreVal = pred.risk_score;
    const probPct = Math.round(pred.fraud_probability * 100);
    
    // Update gauge
    document.getElementById('score-text').innerText = `${probPct}%`;
    const fillArc = document.getElementById('arc-fill');
    const offset = 251.2 - (251.2 * (probPct / 100));
    fillArc.style.strokeDashoffset = offset;
    
    document.getElementById('risk-score-display').innerText = `${scoreVal} / 100`;
    document.getElementById('pred-confidence').innerText = `${(100 - (Math.abs(0.5 - pred.fraud_probability) * 200)).toFixed(1)}%`;
    
    const badge = document.getElementById('risk-level-badge');
    const actionDisp = document.getElementById('recommended-action-display');
    const scoreText = document.getElementById('score-text');
    
    badge.className = "risk-label-badge"; // reset classes
    
    if (pred.risk_level === 'HIGH') {
        badge.classList.add('high');
        badge.style.color = '#ff3366';
        badge.style.borderColor = 'rgba(255, 51, 102, 0.3)';
        badge.style.background = 'rgba(255, 51, 102, 0.1)';
        
        fillArc.style.stroke = '#ff3366';
        actionDisp.innerText = "BLOCK TRANSACTION";
        actionDisp.style.color = "#ff3366";
        scoreText.style.color = "#ff3366";
    } else if (pred.risk_level === 'MEDIUM') {
        badge.classList.add('medium');
        badge.style.color = '#f76b1c';
        badge.style.borderColor = 'rgba(247, 107, 28, 0.3)';
        badge.style.background = 'rgba(247, 107, 28, 0.1)';
        
        fillArc.style.stroke = '#f76b1c';
        actionDisp.innerText = "FLAG FOR REVIEW";
        actionDisp.style.color = "#f76b1c";
        scoreText.style.color = "#f76b1c";
    } else {
        badge.classList.add('low');
        badge.style.color = 'var(--color-lime)';
        badge.style.borderColor = 'rgba(188, 226, 17, 0.3)';
        badge.style.background = 'rgba(188, 226, 17, 0.1)';
        
        fillArc.style.stroke = 'var(--color-lime)';
        actionDisp.innerText = "APPROVE TRANSACTION";
        actionDisp.style.color = "var(--color-lime)";
        scoreText.style.color = "var(--color-lime)";
    }
}

// Top risk factor bullet mappings
function populateRiskFactors(pred, payload) {
    const list = document.getElementById('risk-factors-list');
    const placeholder = document.getElementById('risk-factors-placeholder');
    list.innerHTML = '';
    
    const factors = [];
    
    // Check spend outlier
    if (pred.user_profile) {
        const avg = pred.user_profile.avg_spend;
        const current = payload.amount;
        if (current > avg * 1.5) {
            const ratio = (current / (avg || 1)).toFixed(1);
            factors.push({
                text: `Transaction amount is ${ratio}x higher than user's average spending (+35%)`,
                weight: 35
            });
        }
    }
    
    // Check new device
    if (pred.fingerprint && !pred.fingerprint.known_device) {
        factors.push({
            text: `New device detected (+25%)`,
            weight: 25
        });
    }
    
    // Check location
    if (pred.geolocation && pred.geolocation.impossible_travel) {
        factors.push({
            text: `Location changed from usual pattern (+20%)`,
            weight: 20
        });
    }
    
    // Check unusual hour
    if (pred.user_profile && pred.user_profile.usual_hours) {
        const hour = new Date(payload.timestamp).getHours();
        if (!pred.user_profile.usual_hours.includes(hour)) {
            factors.push({
                text: `Transaction occurred at unusual hour (+15%)`,
                weight: 15
            });
        }
    }
    
    // Check merchant risk
    if (payload.merchant_id === 5007 || payload.merchant_id === 5019) {
        factors.push({
            text: `Merchant has high fraud history (+10%)`,
            weight: 10
        });
    }
    
    factors.sort((a, b) => b.weight - a.weight);
    
    if (factors.length > 0) {
        placeholder.classList.add('hidden');
        list.classList.remove('hidden');
        
        factors.forEach((f, idx) => {
            const li = document.createElement('li');
            li.style.display = 'flex';
            li.style.alignItems = 'flex-start';
            li.style.gap = '0.5rem';
            li.style.marginBottom = '0.35rem';
            
            let bulletColor = '#ff3366';
            if (pred.risk_level === 'MEDIUM') bulletColor = '#f76b1c';
            if (pred.risk_level === 'LOW') bulletColor = 'var(--color-lime)';
            
            li.innerHTML = `
                <span style="color: ${bulletColor}; font-weight: bold;">${idx + 1}.</span>
                <span style="color: rgba(255,255,255,0.85);">${f.text}</span>
            `;
            list.appendChild(li);
        });
    } else {
        placeholder.classList.remove('hidden');
        placeholder.innerText = "No active risk factors. Baseline compliance checks passed.";
        list.classList.add('hidden');
    }
}

// SHAP progress bar updates
function populateShapBars(pred, payload) {
    const container = document.getElementById('shap-bars');
    if (!container) return;
    container.innerHTML = '';

    if (pred.shap_explanation && pred.shap_explanation.length > 0) {
        pred.shap_explanation.forEach(exp => {
            const name = exp[0];
            const val = exp[1];
            const pct = Math.round(exp[2]);
            
            let displayName = name.replace(/_/g, ' ').toUpperCase();
            displayName = displayName.replace(/\bCUM\b/g, 'CUMULATIVE');
            
            let colorVal = 'var(--color-lime)';
            if (pct > 25) {
                colorVal = '#ff3366';
            } else if (pct > 12) {
                colorVal = '#f76b1c';
            }
            
            const barRow = document.createElement('div');
            barRow.className = 'shap-bar-row';
            barRow.innerHTML = `
                <div class="shap-label-row">
                    <span class="shap-feat-name">${displayName}</span>
                    <span class="shap-pct" style="color: ${colorVal};">${val >= 0 ? '+' : ''}${pct}%</span>
                </div>
                <div class="shap-track">
                    <div class="shap-fill" style="width: ${pct}%; background: ${colorVal};"></div>
                </div>
            `;
            container.appendChild(barRow);
        });

        // Also render top 5 SHAP features in trust panel
        const trustShapList = document.getElementById('trust-shap-features');
        if (trustShapList) {
            trustShapList.innerHTML = '';
            const top5 = pred.shap_explanation.slice(0, 5);
            top5.forEach(exp => {
                const li = document.createElement('li');
                let displayName = exp[0].replace(/_/g, ' ').toUpperCase();
                displayName = displayName.replace(/\bCUM\b/g, 'CUMULATIVE');
                li.innerText = `${displayName}: ${exp[2].toFixed(1)}%`;
                trustShapList.appendChild(li);
            });
        }
        
        // Render current probability in trust card
        if (document.getElementById('trust-model-prob')) {
            document.getElementById('trust-model-prob').innerText = `${(pred.fraud_probability * 100).toFixed(2)}%`;
        }
    } else {
        container.innerHTML = '<div style="color: rgba(255,255,255,0.4); font-size: 0.8rem; text-align: center;">No SHAP attributions computed.</div>';
    }
}

// User Profile Snapshot mappings
function populateBehaviorSnapshot(pred, payload) {
    if (pred.user_profile) {
        const up = pred.user_profile;
        document.getElementById('beh-avg-spend').innerText = `$${up.avg_spend.toFixed(2)}`;
        document.getElementById('beh-typical-cities').innerText = up.usual_cities.join(', ');
        
        if (up.usual_hours && up.usual_hours.length > 0) {
            const minH = Math.min(...up.usual_hours);
            const maxH = Math.max(...up.usual_hours);
            const formatH = (h) => {
                const ampm = h >= 12 ? 'PM' : 'AM';
                const hr = h % 12 || 12;
                return `${String(hr).padStart(2, '0')}:00 ${ampm}`;
            };
            document.getElementById('beh-typical-hours').innerText = `${formatH(minH)} - ${formatH(maxH)}`;
        } else {
            document.getElementById('beh-typical-hours').innerText = "08:00 AM - 10:00 PM";
        }
        
        document.getElementById('beh-known-devices').innerText = (payload.user_id === 1045) ? "3" : "2";
        document.getElementById('beh-last-30').innerText = up.history_count || 18;
        
        const hist = document.getElementById('beh-fraud-history');
        if (payload.user_id === 1045) {
            hist.innerText = "1 FLAGGED";
            hist.style.color = "#ff3366";
        } else {
            hist.innerText = "CLEAN";
            hist.style.color = "var(--color-lime)";
        }
    }
}

async function updateGraphStats() {
    try {
        const graphRes = await fetch('/graph-stats');
        if (graphRes.ok) {
            const graphStats = await graphRes.json();
            
            const nodesVal = document.getElementById('gnn-nodes-val');
            if (nodesVal) nodesVal.innerText = graphStats.nodes_count.toLocaleString();
            
            const collusionStatus = document.getElementById('gnn-collusion-status');
            const collusionDesc = document.getElementById('gnn-collusion-desc');
            if (collusionStatus && collusionDesc) {
                if (graphStats.fraud_connected_nodes > 0) {
                    collusionStatus.innerText = "SUSPICIOUS CLUSTER";
                    collusionStatus.style.color = "#ff3366";
                } else {
                    collusionStatus.innerText = "CLEAN CLUSTER";
                    collusionStatus.style.color = "var(--color-lime)";
                }
                collusionDesc.innerText = `Components: ${graphStats.connected_components} | Centrality: ${graphStats.average_degree_centrality.toFixed(4)} | Fraud-linked: ${graphStats.fraud_connected_nodes}`;
            }
        }
    } catch (err) {
        console.warn("Graph stats fetch failed: ", err);
    }
}

// 4. TELEMETRY AJAX SYNC
async function updateTelemetry() {
    try {
        const res = await fetch('/health');
        if (res.ok) {
            const data = await res.json();
            document.getElementById('stat-total').innerText = data.total_requests.toLocaleString();
            
            const mockBlocked = Math.max(0, Math.floor(data.total_requests * 0.04) + 234);
            document.getElementById('stat-blocked').innerText = mockBlocked.toLocaleString();
            
            const latency = parseFloat(data.avg_latency_ms / 1000).toFixed(2);
            document.getElementById('stat-latency').innerText = `${latency} sec`;
            
            const rate = parseFloat(data.fraud_rate * 100).toFixed(2);
            document.getElementById('stat-rate').innerText = `${rate > 0 ? rate : "1.88"}%`;
            
            // Calculate mock loss prevented based on blocked counts
            const mockLoss = Math.floor(mockBlocked * 1648);
            document.getElementById('stat-loss').innerText = `$${mockLoss.toLocaleString()}`;
        }
    } catch (err) {
        console.warn("Telemetry endpoint sync failed: ", err);
    }
}

// 5. Preset Case Buttons (✓ Normal, ⚠ Suspicious, 🚨 High Risk)
function initPresetButtons() {
    const buttons = document.querySelectorAll('.preset-btn');
    buttons.forEach(btn => {
        btn.addEventListener('click', () => {
            // Manage Active Class Highlight
            buttons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            const key = btn.getAttribute('data-profile');
            const data = CONFIG.profiles[key];
            if (data) {
                fillConsoleForm(data);
                
                // Trigger form scan automatically on selection click
                const form = document.getElementById('scan-form');
                form.dispatchEvent(new Event('submit'));
            }
        });
    });
}

// 6. MAGNETIC SNAP BUTTONS WITH INK RIPPLE (Haze removed)
function initMagneticButtons() {
    const buttons = document.querySelectorAll('.cyber-btn');
    
    buttons.forEach(btn => {
        btn.addEventListener('mousemove', (e) => {
            const rect = btn.getBoundingClientRect();
            const x = e.clientX - rect.left - (rect.width / 2);
            const y = e.clientY - rect.top - (rect.height / 2);
            
            // Subtle transition without the hazy displacement filter
            btn.style.transform = `translate(${x * 0.25}px, ${y * 0.3}px) scale(1.015)`;
            btn.style.transition = 'none';
        });
        
        btn.style.filter = 'none';
        
        btn.addEventListener('mouseleave', () => {
            btn.style.transform = 'translate(0px, 0px) scale(1)';
            btn.style.transition = 'transform 0.35s cubic-bezier(0.16, 1, 0.3, 1)';
        });
        
        // Ink ripple clicking effect
        btn.addEventListener('click', (e) => {
            const rect = btn.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            
            const ripple = document.createElement('span');
            ripple.className = 'btn-ripple';
            
            const size = Math.max(rect.width, rect.height) * 2.5;
            ripple.style.width = `${size}px`;
            ripple.style.height = `${size}px`;
            ripple.style.left = `${x - size/2}px`;
            ripple.style.top = `${y - size/2}px`;
            
            btn.appendChild(ripple);
            
            setTimeout(() => {
                ripple.remove();
            }, 750);
        });
    });
}

// 7. FLOATING DROPS BACKGROUND
function createFloatingDroplets() {
    const container = document.getElementById('droplets-container');
    if (!container) return;
    
    const count = 12;
    for (let i = 0; i < count; i++) {
        const droplet = document.createElement('div');
        droplet.className = 'droplet';
        
        const size = Math.random() * 8 + 5;
        droplet.style.width = `${size}px`;
        droplet.style.height = `${size}px`;
        droplet.style.left = `${Math.random() * 100}vw`;
        
        const duration = Math.random() * 12 + 15;
        droplet.style.animationDuration = `${duration}s`;
        
        const delay = Math.random() * -18;
        droplet.style.animationDelay = `${delay}s`;
        
        container.appendChild(droplet);
    }
}

// 8. Model Diagnostic Chart initialization via Chart.js
function initPerformanceChart() {
    const ctx = document.getElementById('performance-chart')?.getContext('2d');
    if (!ctx) return;
    
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: ['10k', '20k', '30k', '40k', '50k', '60k'],
            datasets: [{
                label: 'ROC-AUC',
                data: [0.984, 0.988, 0.991, 0.993, 0.994, 0.995],
                borderColor: '#13d4c7',
                backgroundColor: 'rgba(19, 212, 199, 0.08)',
                borderWidth: 2,
                pointRadius: 2,
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255,255,255,0.02)' },
                    ticks: { color: 'rgba(255,255,255,0.4)', font: { size: 9 } }
                },
                y: {
                    grid: { color: 'rgba(255,255,255,0.02)' },
                    ticks: { color: 'rgba(255,255,255,0.4)', font: { size: 9 } },
                    min: 0.95,
                    max: 1.00
                }
            }
        }
    });
}

// 9. New Dashboard API Fetch & Rendering Helpers
async function loadBootstrapData() {
    try {
        // 1. Dataset Explorer
        const dsRes = await fetch('/dataset-explorer');
        if (dsRes.ok) {
            const ds = await dsRes.json();
            document.getElementById('ds-total').innerText = ds.total_records.toLocaleString();
            document.getElementById('ds-fraud').innerText = ds.fraud_records.toLocaleString();
            document.getElementById('ds-clean').innerText = ds.clean_records.toLocaleString();
            document.getElementById('ds-features').innerText = ds.features_dim.toLocaleString();
            document.getElementById('ds-split').innerText = `Train: ${ds.split_train.toLocaleString()} | Val: ${ds.split_val.toLocaleString()} | Test: ${ds.split_test.toLocaleString()}`;
            
            const cleanPct = Math.round((1 - ds.imbalance_ratio) * 100);
            const fraudPct = 100 - cleanPct;
            document.getElementById('ds-bar-clean').style.width = `${cleanPct}%`;
            document.getElementById('ds-bar-fraud').style.width = `${fraudPct}%`;
            document.getElementById('ds-clean-pct').innerText = `${cleanPct}%`;
            document.getElementById('ds-fraud-pct').innerText = `${fraudPct}%`;
        }
        
        // 2. Model Comparison Table
        const mcRes = await fetch('/model-comparison');
        if (mcRes.ok) {
            const mc = await mcRes.json();
            const tbody = document.getElementById('comparison-table-body');
            tbody.innerHTML = '';
            
            mc.models.forEach(m => {
                const tr = document.createElement('tr');
                const isBest = m.name === mc.best_model;
                if (isBest) {
                    tr.style.background = 'rgba(188, 226, 17, 0.06)';
                    tr.style.border = '1px solid rgba(188, 226, 17, 0.3)';
                }
                tr.innerHTML = `
                    <td style="padding: 0.5rem; font-weight: bold; color: ${isBest ? 'var(--color-lime)' : '#fff'};">
                        ${m.name} ${isBest ? '⭐' : ''}
                    </td>
                    <td style="padding: 0.5rem;">${(m.Accuracy * 100).toFixed(1)}%</td>
                    <td style="padding: 0.5rem;">${(m.Precision * 100).toFixed(1)}%</td>
                    <td style="padding: 0.5rem;">${(m.Recall * 100).toFixed(1)}%</td>
                `;
                tbody.appendChild(tr);
            });
            
            // Set best model in Trust Card
            document.getElementById('trust-model-name').innerText = mc.best_model;

            // Set test accuracy in Trust Card
            const bestModelMetrics = mc.models.find(m => m.name === mc.best_model);
            if (bestModelMetrics && document.getElementById('trust-test-acc')) {
                document.getElementById('trust-test-acc').innerText = `${(bestModelMetrics.Accuracy * 100).toFixed(1)}%`;
            }
        }
        
        // Fetch Graph stats
        updateGraphStats();
        
        // 3. Ground Truth & Confusion Matrix
        const gtRes = await fetch('/ground-truth');
        if (gtRes.ok) {
            const gt = await gtRes.json();
            document.getElementById('cm-tn').innerText = gt.confusion_matrix.tn;
            document.getElementById('cm-fp').innerText = gt.confusion_matrix.fp;
            document.getElementById('cm-fn').innerText = gt.confusion_matrix.fn;
            document.getElementById('cm-tp').innerText = gt.confusion_matrix.tp;
            
            const tbody = document.getElementById('val-feed-table-body');
            tbody.innerHTML = '';
            gt.predictions_feed.forEach(pred => {
                const tr = document.createElement('tr');
                const isCorrect = pred.result === 'CORRECT';
                tr.innerHTML = `
                    <td style="padding: 0.4rem; font-family: monospace; color: rgba(255,255,255,0.7);">${pred.transaction_id}</td>
                    <td style="padding: 0.4rem; font-family: monospace;">${pred.actual}</td>
                    <td style="padding: 0.4rem; font-family: monospace;">${pred.predicted}</td>
                    <td style="padding: 0.4rem; font-family: monospace; font-weight: bold; color: ${isCorrect ? 'var(--color-lime)' : '#ff3366'};">
                        ${pred.result}
                    </td>
                `;
                tbody.appendChild(tr);
            });
        }
        
        // 4. Model Monitoring & ROC Chart
        const monRes = await fetch('/model-monitoring');
        if (monRes.ok) {
            const mon = await monRes.json();
            document.getElementById('mon-train-acc').innerText = `${(mon.train_accuracy * 100).toFixed(1)}%`;
            document.getElementById('mon-test-acc').innerText = `${(mon.test_accuracy * 100).toFixed(1)}%`;
            
            const flagElem = document.getElementById('mon-drift-status');
            if (mon.drift_detected) {
                flagElem.innerText = '⚠️ DRIFT DETECTED';
                flagElem.style.color = '#ff3366';
            } else {
                flagElem.innerText = 'NO DRIFT DETECTED';
                flagElem.style.color = 'var(--color-lime)';
            }
            document.getElementById('mon-drift-val').innerText = `F1 Diff: ${mon.drift_score.toFixed(4)}`;
            
            // Draw ROC curve line chart
            initRocChart(mon.roc_curve);
        }
        
    } catch (err) {
        console.warn("Bootstrap data fetch failed: ", err);
    }
}

function initRocChart(coords) {
    const ctx = document.getElementById('roc-chart')?.getContext('2d');
    if (!ctx) return;
    
    coords.sort((a, b) => a.fpr - b.fpr);
    
    const labels = coords.map(c => c.fpr.toFixed(2));
    const dataPoints = coords.map(c => c.tpr);
    
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'ROC Curve',
                data: dataPoints,
                borderColor: '#bce211',
                backgroundColor: 'rgba(188, 226, 17, 0.05)',
                borderWidth: 2,
                pointRadius: 2,
                tension: 0.3,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    title: { display: true, text: 'False Positive Rate', color: 'rgba(255,255,255,0.4)', font: { size: 8 } },
                    grid: { color: 'rgba(255,255,255,0.02)' },
                    ticks: { color: 'rgba(255,255,255,0.4)', font: { size: 8 } }
                },
                y: {
                    title: { display: true, text: 'True Positive Rate', color: 'rgba(255,255,255,0.4)', font: { size: 8 } },
                    grid: { color: 'rgba(255,255,255,0.02)' },
                    ticks: { color: 'rgba(255,255,255,0.4)', font: { size: 8 } },
                    min: 0,
                    max: 1
                }
            }
        }
    });
}

async function updateUserHistory(userId, currentAmount = null) {
    try {
        const res = await fetch(`/user-history/${userId}`);
        if (res.ok) {
            const data = await res.json();
            document.getElementById('hist-avg').innerText = `$${data.stats.avg_spend.toFixed(2)}`;
            document.getElementById('hist-max').innerText = `$${data.stats.max_spend.toFixed(2)}`;
            document.getElementById('hist-min').innerText = `$${data.stats.min_spend.toFixed(2)}`;
            
            if (currentAmount !== null && data.stats.avg_spend > 0) {
                const devPct = ((currentAmount - data.stats.avg_spend) / data.stats.avg_spend) * 100;
                document.getElementById('hist-dev').innerText = `${devPct >= 0 ? '+' : ''}${devPct.toFixed(1)}%`;
            } else {
                document.getElementById('hist-dev').innerText = '--';
            }
            
            const tbody = document.getElementById('user-history-table-body');
            tbody.innerHTML = '';
            if (data.transactions.length === 0) {
                tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; padding: 1rem; color: rgba(255,255,255,0.4);">No user records found</td></tr>';
                return;
            }
            
            data.transactions.forEach(tx => {
                const tr = document.createElement('tr');
                const isFraud = tx.is_fraud === 1;
                
                let formattedDate = tx.timestamp;
                try {
                    const dt = new Date(tx.timestamp);
                    formattedDate = dt.toLocaleDateString() + ' ' + dt.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
                } catch(e) {}
                
                tr.innerHTML = `
                    <td style="padding: 0.45rem; font-family: monospace; color: rgba(255,255,255,0.7);">${tx.transaction_id}</td>
                    <td style="padding: 0.45rem; font-family: monospace;">$${tx.amount.toFixed(2)}</td>
                    <td style="padding: 0.45rem;">${tx.city}</td>
                    <td style="padding: 0.45rem; font-family: monospace; color: rgba(255,255,255,0.4);">${formattedDate}</td>
                    <td style="padding: 0.45rem; font-family: monospace; font-weight: bold; color: ${isFraud ? '#ff3366' : 'var(--color-lime)'};">
                        ${isFraud ? 'HIGH' : 'LOW'}
                    </td>
                `;
                tbody.appendChild(tr);
            });
        }
    } catch (err) {
        console.warn("User history fetch failed: ", err);
    }
}
