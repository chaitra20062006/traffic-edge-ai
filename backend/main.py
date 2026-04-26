"""
main.py
-------
FastAPI backend for the Edge AI Smart Traffic Signal System.

Endpoints
---------
GET /               → health check
GET /traffic-data   → current lane counts, signal state, ambulance alert
GET /video-feed     → MJPEG stream with bounding boxes

Run
---
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

    # or from the traffic-ai/ folder:
    python -m uvicorn backend.main:app --port 8000

Environment variables (optional)
---------------------------------
    VIDEO_SOURCE   – webcam index (0, 1, …) or path to video file
                    default: 0  (first webcam)
    ENABLE_SIREN   – "1" to enable microphone siren detection
"""

import os
import cv2
import time
import threading
import numpy as np
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

from backend.detector import TrafficDetector
from backend.signal_logic import SignalController, congestion_level, compute_green_time
from backend.siren_detection import SirenDetector

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Edge AI Traffic Signal API",
    description="Offline vehicle detection & dynamic signal control",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow the local frontend
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config from env ────────────────────────────────────────────────────────────
VIDEO_SOURCE  = os.environ.get("VIDEO_SOURCE", "0")
ENABLE_SIREN  = os.environ.get("ENABLE_SIREN", "0") == "1"
NUM_LANES     = 4

# ── Shared state (written by bg thread, read by API) ──────────────────────────
state_lock = threading.Lock()
shared_state: dict = {
    "lane_counts":        [0, 0, 0, 0],
    "congestion_levels":  ["LOW", "LOW", "LOW", "LOW"],
    "green_times":        [10, 10, 10, 10],
    "green_lane":         0,
    "time_remaining":     10.0,
    "ambulance_detected": False,
    "ambulance_lane":     None,
    "emergency_active":   False,
    "siren_detected":     False,
    "lanes":              [],          # full lane objects from SignalController
}

# Latest annotated frame for MJPEG streaming
frame_lock = threading.Lock()
latest_frame: Optional[np.ndarray] = None

# ── Background video + detection thread ───────────────────────────────────────

def parse_source(src: str):
    """Return int for webcam index, else str path."""
    try:
        return int(src)
    except ValueError:
        return src


def detection_loop():
    """
    Runs forever in a background daemon thread.
    Captures frames, runs YOLO, updates shared_state.
    """
    global latest_frame

    source = parse_source(VIDEO_SOURCE)
    detector   = TrafficDetector(num_lanes=NUM_LANES)
    controller = SignalController(num_lanes=NUM_LANES)
    siren_det  = SirenDetector()

    if ENABLE_SIREN:
        siren_det.start()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Main] ❌ Could not open video source: {source}")
        return

    print(f"[Main] ✅ Video source opened: {source}")

    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop video file; for webcam this shouldn't happen
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # ── Detection ──────────────────────────────────────────────────────────
        result = detector.process_frame(frame)

        lane_counts        = result["lane_counts"]
        ambulance_detected = result["ambulance_detected"]
        ambulance_lane     = result["ambulance_lane"]
        annotated          = result["annotated_frame"]

        # Combine vision + audio ambulance signals
        siren = siren_det.siren_detected if ENABLE_SIREN else False
        if siren and not ambulance_detected:
            # Audio hint: if siren heard but no visual, flag the busiest lane
            ambulance_detected = True
            ambulance_lane = lane_counts.index(max(lane_counts))

        # ── Signal controller ──────────────────────────────────────────────────
        controller.update(
            lane_counts        = lane_counts,
            ambulance_detected = ambulance_detected,
            ambulance_lane     = ambulance_lane,
        )
        signal_state = controller.get_state()

        # ── Draw signal indicator on frame ─────────────────────────────────────
        _draw_signal_indicator(annotated, signal_state, ambulance_detected)

        # ── Update shared state ────────────────────────────────────────────────
        with state_lock:
            shared_state["lane_counts"]        = lane_counts
            shared_state["congestion_levels"]  = [
                congestion_level(c) for c in lane_counts
            ]
            shared_state["green_times"]        = [
                compute_green_time(c) for c in lane_counts
            ]
            shared_state["green_lane"]         = signal_state["green_lane"]
            shared_state["time_remaining"]     = signal_state["time_remaining"]
            shared_state["ambulance_detected"] = ambulance_detected
            shared_state["ambulance_lane"]     = ambulance_lane
            shared_state["emergency_active"]   = signal_state["emergency_active"]
            shared_state["siren_detected"]     = siren
            shared_state["lanes"]              = signal_state["lanes"]

        # ── Update frame for streaming ─────────────────────────────────────────
        with frame_lock:
            latest_frame = annotated.copy()

        time.sleep(0.05)   # ~20 FPS cap


def _draw_signal_indicator(frame: np.ndarray, signal_state: dict, ambulance: bool):
    """Overlay a signal status banner at the bottom of the frame."""
    h, w = frame.shape[:2]
    green_lane   = signal_state["green_lane"]
    remaining    = signal_state["time_remaining"]

    banner_y = h - 50
    cv2.rectangle(frame, (0, banner_y), (w, h), (20, 20, 20), -1)

    if ambulance:
        text  = f"🚨 AMBULANCE EMERGENCY — Lane {green_lane + 1} CLEAR"
        color = (0, 0, 255)
    else:
        text  = f"GREEN: Lane {green_lane + 1}   |   {remaining:.0f}s remaining"
        color = (0, 220, 60)

    cv2.putText(frame, text, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


# ── MJPEG generator ───────────────────────────────────────────────────────────

def generate_mjpeg():
    """Yield JPEG-encoded frames for the /video-feed endpoint."""
    while True:
        with frame_lock:
            frame = latest_frame

        if frame is None:
            time.sleep(0.05)
            continue

        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg.tobytes()
            + b"\r\n"
        )
        time.sleep(0.05)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def health_check():
    return {"status": "ok", "message": "Edge AI Traffic Signal API is running."}


@app.get("/traffic-data", tags=["Traffic"])
def get_traffic_data():
    """
    Returns current traffic state:
    - lane_counts       : vehicles per lane
    - congestion_levels : LOW / MEDIUM / HIGH per lane
    - green_times       : computed green seconds per lane
    - green_lane        : 0-indexed lane currently green
    - time_remaining    : seconds left on current green phase
    - ambulance_detected: True if ambulance visible/heard
    - ambulance_lane    : 0-indexed lane with ambulance (or null)
    - emergency_active  : True during ambulance override
    - lanes             : full per-lane detail objects
    """
    with state_lock:
        return JSONResponse(content=dict(shared_state))


@app.get("/video-feed", tags=["Video"])
def video_feed():
    """Live MJPEG stream with bounding boxes and lane overlays."""
    return StreamingResponse(
        generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
def start_background_thread():
    """Launch the detection loop in a daemon thread when the server starts."""
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    print("[Main] Detection thread started.")
