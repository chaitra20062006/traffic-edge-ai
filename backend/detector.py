"""
detector.py
-----------
YOLOv8-based vehicle and ambulance detector.

Responsibilities:
  - Load YOLOv8 model (pretrained COCO or custom ambulance model)
  - Process each video frame
  - Divide frame into N lanes (default 4)
  - Count vehicles per lane
  - Detect ambulances in each lane
  - Return annotated frame + detection results
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

# ── COCO class IDs we treat as "vehicles" ──────────────────────────────────────
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ── Color palette for bounding boxes (BGR) ─────────────────────────────────────
COLORS = {
    "car":        (0, 200, 255),   # yellow-orange
    "motorcycle": (255, 100, 0),   # blue
    "bus":        (0, 255, 100),   # green
    "truck":      (0, 80, 255),    # red-orange
    "ambulance":  (0, 0, 255),     # pure red
}


class TrafficDetector:
    """
    Detects vehicles and ambulances in a video frame.

    Parameters
    ----------
    base_model_path : str
        Path to the base YOLOv8 weights (e.g., yolov8n.pt).
        Will be auto-downloaded on first run if not present.
    ambulance_model_path : str | None
        Path to a custom YOLOv8 model trained to detect ambulances.
        If None or file missing, ambulance detection falls back to
        class-name matching in the base model.
    num_lanes : int
        Number of horizontal lanes to divide the frame into.
    conf_threshold : float
        Minimum confidence score to accept a detection.
    """

    def __init__(
        self,
        base_model_path: str = "models/yolov8n.pt",
        ambulance_model_path: str | None = "models/ambulance_model.pt",
        num_lanes: int = 4,
        conf_threshold: float = 0.4,
    ):
        self.num_lanes = num_lanes
        self.conf = conf_threshold

        # Load base vehicle-detection model
        print(f"[Detector] Loading base model: {base_model_path}")
        self.base_model = YOLO(base_model_path)

        # Load ambulance model if available
        self.ambulance_model = None
        if ambulance_model_path and os.path.exists(ambulance_model_path):
            print(f"[Detector] Loading ambulance model: {ambulance_model_path}")
            self.ambulance_model = YOLO(ambulance_model_path)
        else:
            print("[Detector] Ambulance model not found – using base-model class-name fallback.")

    # ── Public API ─────────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Run detection on a single BGR frame.

        Returns
        -------
        dict with keys:
            lane_counts        : list[int]  – vehicle count per lane
            ambulance_detected : bool       – True if any ambulance found
            ambulance_lane     : int | None – 0-indexed lane with ambulance
            annotated_frame    : np.ndarray – frame with boxes drawn
        """
        h, w = frame.shape[:2]
        lane_width = w // self.num_lanes

        lane_counts = [0] * self.num_lanes
        ambulance_detected = False
        ambulance_lane = None
        annotated = frame.copy()

        # ── 1. Detect regular vehicles ─────────────────────────────────────────
        results = self.base_model(frame, conf=self.conf, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = VEHICLE_CLASS_IDS.get(cls_id)

            # Check if base model itself names this "ambulance"
            base_class_name = self.base_model.names.get(cls_id, "").lower()
            if "ambulance" in base_class_name:
                label = "ambulance"

            if label is None:
                continue  # not a vehicle we care about

            # Determine lane by centre-x of bounding box
            cx = (x1 + x2) // 2
            lane_idx = min(cx // lane_width, self.num_lanes - 1)

            if label == "ambulance":
                ambulance_detected = True
                ambulance_lane = lane_idx
            else:
                lane_counts[lane_idx] += 1

            # Draw bounding box
            color = COLORS.get(label, (200, 200, 200))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"{label} {conf:.2f}",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )

        # ── 2. Custom ambulance model (extra pass) ─────────────────────────────
        if self.ambulance_model and not ambulance_detected:
            amb_results = self.ambulance_model(frame, conf=self.conf, verbose=False)[0]
            for box in amb_results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cx = (x1 + x2) // 2
                lane_idx = min(cx // lane_width, self.num_lanes - 1)
                ambulance_detected = True
                ambulance_lane = lane_idx

                cv2.rectangle(annotated, (x1, y1), (x2, y2), COLORS["ambulance"], 3)
                cv2.putText(
                    annotated,
                    f"AMBULANCE {conf:.2f}",
                    (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS["ambulance"], 2,
                )

        # ── 3. Draw lane dividers + count overlay ──────────────────────────────
        self._draw_lane_overlay(annotated, lane_counts, lane_width, h, ambulance_lane)

        return {
            "lane_counts":        lane_counts,
            "ambulance_detected": ambulance_detected,
            "ambulance_lane":     ambulance_lane,
            "annotated_frame":    annotated,
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    def _draw_lane_overlay(
        self,
        frame: np.ndarray,
        lane_counts: list,
        lane_width: int,
        height: int,
        ambulance_lane: int | None,
    ):
        """Draw vertical lane dividers and vehicle-count labels."""
        for i in range(self.num_lanes):
            x = i * lane_width

            # Divider line
            cv2.line(frame, (x, 0), (x, height), (180, 180, 180), 1)

            # Lane label background
            label = f"L{i+1}: {lane_counts[i]} veh"
            bg_color = (0, 0, 200) if i == ambulance_lane else (30, 30, 30)
            cv2.rectangle(frame, (x + 4, 6), (x + 160, 34), bg_color, -1)
            cv2.putText(
                frame, label,
                (x + 8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            )
