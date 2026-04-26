/**
 * script.js
 * Dashboard controller for the Edge AI Traffic Signal System.
 *
 * Fetches /traffic-data from the FastAPI backend every 2 seconds
 * and updates all UI elements accordingly.
 */

const API_BASE = "http://localhost:8000";
const REFRESH_MS = 2000;
const MAX_VEHICLES = 30;   // upper bound for progress bars (visual scale)
const RING_CIRCUMFERENCE = 2 * Math.PI * 52;  // matches SVG r="52"

// ── DOM refs ──────────────────────────────────────────────────────────────────
const connectionStatus = document.getElementById("connectionStatus");
const ambulanceAlert = document.getElementById("ambulanceAlert");
const alertText = document.getElementById("alertText");
const activeLaneBadge = document.getElementById("activeLaneBadge");
const countdownSeconds = document.getElementById("countdownSeconds");
const ringProgress = document.getElementById("ringProgress");
const signalLabel = document.getElementById("signalLabel");
const totalVehiclesEl = document.getElementById("totalVehicles");
const maxLaneEl = document.getElementById("maxLane");
const emergencyStatusEl = document.getElementById("emergencyStatus");

// ── Fetch traffic data ────────────────────────────────────────────────────────
async function fetchTrafficData() {
    try {
        const response = await fetch(`${API_BASE}/traffic-data`);

        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const data = await response.json();
        updateDashboard(data);
        setConnectionStatus(true);

    } catch (err) {
        setConnectionStatus(false);
        console.warn("[Dashboard] Could not reach backend:", err.message);
    }
}

// ── Update all dashboard elements ─────────────────────────────────────────────
function updateDashboard(data) {
    const {
        lane_counts,
        congestion_levels,
        green_times,
        green_lane,
        time_remaining,
        ambulance_detected,
        ambulance_lane,
        emergency_active,
    } = data;

    // ── Lane cards ──────────────────────────────────────────────────────────────
    let totalVehicles = 0;
    let maxCount = -1;
    let maxLaneIdx = 0;

    lane_counts.forEach((count, i) => {
        totalVehicles += count;
        if (count > maxCount) { maxCount = count; maxLaneIdx = i; }

        // Count number
        el(`count-${i}`).textContent = count;

        // Congestion badge
        const badge = el(`cong-${i}`);
        badge.textContent = congestion_levels[i];
        badge.className = `congestion-badge ${congestion_levels[i]}`;

        // Progress bar (clamp to MAX_VEHICLES for visual)
        const pct = Math.min((count / MAX_VEHICLES) * 100, 100);
        el(`bar-${i}`).style.width = `${pct}%`;

        // Green time label
        el(`gt-${i}`).textContent = green_times[i];

        // Card active state
        const card = el(`lane-card-${i}`);
        card.className = "lane-card";
        if (emergency_active && i === ambulance_lane) {
            card.classList.add("is-emergency");
        } else if (i === green_lane) {
            card.classList.add("is-green");
        }

        // Mini traffic lights
        updateMiniLight(i, green_lane, emergency_active, ambulance_lane);
    });

    // ── Signal panel ────────────────────────────────────────────────────────────
    const greenLaneNum = green_lane + 1;
    activeLaneBadge.textContent = emergency_active
        ? `🚨 EMERGENCY — Lane ${greenLaneNum}`
        : `▶ Green — Lane ${greenLaneNum}`;

    countdownSeconds.textContent = Math.round(time_remaining);

    // Ring progress
    const maxTime = green_times[green_lane] || 60;
    const fraction = Math.min(time_remaining / maxTime, 1);
    const offset = RING_CIRCUMFERENCE * (1 - fraction);
    ringProgress.style.strokeDashoffset = offset;

    if (emergency_active) {
        ringProgress.classList.add("emergency");
        signalLabel.textContent = `⚡ Emergency override — Lane ${greenLaneNum} cleared`;
    } else {
        ringProgress.classList.remove("emergency");
        signalLabel.textContent = `Lane ${greenLaneNum} has green signal`;
    }

    // ── Ambulance alert banner ──────────────────────────────────────────────────
    if (ambulance_detected) {
        ambulanceAlert.classList.remove("hidden");
        const laneStr = ambulance_lane !== null ? `Lane ${ambulance_lane + 1}` : "detected";
        alertText.textContent = `AMBULANCE DETECTED IN ${laneStr.toUpperCase()} — CLEARING NOW`;
    } else {
        ambulanceAlert.classList.add("hidden");
    }

    // ── Stats footer ────────────────────────────────────────────────────────────
    totalVehiclesEl.textContent = totalVehicles;
    maxLaneEl.textContent = `Lane ${maxLaneIdx + 1} (${maxCount})`;
    emergencyStatusEl.textContent = ambulance_detected ? "🚨 ACTIVE" : "None";
    emergencyStatusEl.style.color = ambulance_detected ? "var(--red)" : "var(--text-primary)";
}

// ── Mini traffic light updater ────────────────────────────────────────────────
function updateMiniLight(laneIdx, greenLane, emergency, ambulanceLane) {
    const item = el(`mini-${laneIdx}`);
    item.className = "mini-light-item";

    if (emergency && laneIdx === ambulanceLane) {
        item.classList.add("is-emergency");
    } else if (laneIdx === greenLane) {
        item.classList.add("is-green");
    } else {
        item.classList.add("is-red");
    }
}

// ── Connection status ─────────────────────────────────────────────────────────
function setConnectionStatus(online) {
    if (online) {
        connectionStatus.textContent = "● Online";
        connectionStatus.className = "status-pill online";
    } else {
        connectionStatus.textContent = "● Offline";
        connectionStatus.className = "status-pill offline";
    }
}

// ── Utility ───────────────────────────────────────────────────────────────────
function el(id) { return document.getElementById(id); }

// ── Kickoff ───────────────────────────────────────────────────────────────────
fetchTrafficData();                         // immediate first load
setInterval(fetchTrafficData, REFRESH_MS);  // then every 2 s
