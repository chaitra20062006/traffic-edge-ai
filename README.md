# 🚦 Edge AI Smart Traffic Signal System
### AMD Slingshot Hackathon · Fully Offline Edge AI

A real-time, fully offline traffic signal controller powered by **YOLOv8** on the edge.
- Counts vehicles per lane → clears the **busiest lane first**
- Detects ambulances → **immediate green override**  
- Live dashboard with vehicle counts, congestion levels, and signal state

---

## 📁 Project Structure

```
traffic-ai/
├── backend/
│   ├── main.py            ← FastAPI server + video capture loop
│   ├── detector.py        ← YOLOv8 vehicle & ambulance detection
│   ├── signal_logic.py    ← Dynamic signal timing controller
│   └── siren_detection.py ← Optional audio siren detection
├── frontend/
│   ├── index.html         ← Dashboard UI
│   ├── style.css          ← Dark glassmorphism styling
│   └── script.js          ← Auto-refresh every 2s
├── models/
│   ├── yolov8n.pt         ← Downloaded automatically on first run
│   └── ambulance_model.pt ← Optional custom model (see training below)
├── dataset/
│   ├── images/train|val   ← Your ambulance images
│   ├── labels/train|val   ← YOLO format annotations
│   └── data.yaml          ← Dataset config
└── requirements.txt
```

---

## ⚡ Quick Start

### Step 1 — Install dependencies
```bash
cd traffic-ai
pip install -r requirements.txt
```

> **Note:** `yolov8n.pt` is downloaded automatically on first run (one-time, ~6 MB).

### Step 2 — Start the backend (webcam)
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

**Use a video file instead of webcam:**
```bash
set VIDEO_SOURCE=C:\path\to\traffic_video.mp4
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

**Enable siren detection (microphone):**
```bash
set ENABLE_SIREN=1
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### Step 3 — Open the dashboard
```
Double-click  frontend/index.html
OR open in browser: file:///C:/path/to/traffic-ai/frontend/index.html
```

---

## 🧠 Signal Logic

| Condition | Behaviour |
|-----------|-----------|
| Normal operation | Lane with the **most vehicles** gets green first |
| Tie | Lane that has been **waiting longest** gets priority |
| Any lane waiting > 120s | Automatically promoted (starvation prevention) |
| **Ambulance detected** | **Immediate green override** on that lane — all other rules paused |
| Green time formula | `min(10 + vehicle_count, 60)` seconds |
| Congestion: LOW | 0–5 vehicles |
| Congestion: MEDIUM | 6–20 vehicles |
| Congestion: HIGH | 21+ vehicles |

---

## 🚑 Ambulance Training (Optional but Recommended)

### Step 1 — Collect images
- 100–200 ambulance images (see `dataset/README.md` for sources)
- Split: 70% train / 30% val

### Step 2 — Label with LabelImg
```bash
pip install labelImg
labelImg
```
Open `dataset/images/train/`, set format to **YOLO**, save labels to `dataset/labels/train/`.

### Step 3 — Train
```bash
yolo task=detect mode=train model=yolov8n.pt data=dataset/data.yaml epochs=50 imgsz=640
```

### Step 4 — Copy best weights
```bash
copy runs\detect\train\weights\best.pt models\ambulance_model.pt
```

Restart the server — the new model is picked up automatically.

---

## 🌐 REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/traffic-data` | GET | Full traffic state (JSON) |
| `/video-feed` | GET | MJPEG stream with bounding boxes |

### `/traffic-data` Response
```json
{
  "lane_counts":        [3, 12, 0, 25],
  "congestion_levels":  ["LOW", "MEDIUM", "LOW", "HIGH"],
  "green_times":        [13, 22, 10, 35],
  "green_lane":         3,
  "time_remaining":     28.5,
  "ambulance_detected": false,
  "ambulance_lane":     null,
  "emergency_active":   false,
  "lanes": [
    { "lane_id": 0, "vehicle_count": 3, "congestion": "LOW", "green_time": 13, "is_green": false, "wait_time": 45.2 },
    ...
  ]
}
```

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|------------|
| AI Inference | YOLOv8 (Ultralytics) — local, no cloud |
| Backend | FastAPI + Uvicorn |
| Video | OpenCV |
| Audio (optional) | librosa + sounddevice |
| Frontend | Vanilla HTML/CSS/JS |
| Communication | REST + Fetch API + MJPEG stream |

---

## 📦 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `VIDEO_SOURCE` | `0` | Webcam index or video file path |
| `ENABLE_SIREN` | `0` | Set to `1` to enable microphone siren detection |

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| Webcam not opening | Try `set VIDEO_SOURCE=1` (second webcam) |
| Model download fails | Manually place `yolov8n.pt` in `models/` |
| CORS error in browser | Ensure backend is running on port 8000 |
| Siren detection errors | `pip install librosa sounddevice` |
| Low detection accuracy | Train custom ambulance model (see above) |

---

*Built for AMD Slingshot Hackathon · 100% offline Edge AI*
