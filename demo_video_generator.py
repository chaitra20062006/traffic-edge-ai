"""
demo_video_generator.py
-----------------------
Generates a synthetic top-down traffic demo video with:
  - 4 lanes with moving vehicles (cars, buses, trucks)
  - An ambulance that enters mid-video → triggers emergency signal
  - Full signal-state overlays matching the real dashboard

Run:
    python demo_video_generator.py

Output:
    demo_traffic.mp4  (in the traffic-ai/ folder)
"""

from typing import Optional
import cv2
import numpy as np
import random
import math

# ── Video settings ────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 900, 600
FPS = 30
DURATION_SEC = 12          # total video length
TOTAL_FRAMES = FPS * DURATION_SEC
OUTPUT_FILE = "demo_traffic.mp4"

# ── Lane setup (4 vertical lanes) ────────────────────────────────────────────
NUM_LANES = 4
LANE_W = WIDTH // NUM_LANES
LANE_CENTERS = [LANE_W * i + LANE_W // 2 for i in range(NUM_LANES)]

# ── Colors (BGR) ──────────────────────────────────────────────────────────────
C_ROAD      = (40, 40, 40)
C_LANE_LINE = (160, 160, 160)
C_CAR       = (0, 200, 255)
C_BUS       = (0, 200, 80)
C_TRUCK     = (0, 120, 255)
C_AMBULANCE = (0, 0, 255)
C_WHITE     = (255, 255, 255)
C_GREEN_SIG = (0, 230, 80)
C_RED_SIG   = (0, 0, 220)
C_AMBER_SIG = (0, 170, 255)
C_BANNER    = (20, 20, 180)
C_DARK      = (20, 20, 20)

# ── Vehicle class ─────────────────────────────────────────────────────────────

class Vehicle:
    TYPES = {
        "car":   {"w": 36, "h": 60, "color": C_CAR,   "speed_range": (3, 5)},
        "bus":   {"w": 44, "h": 90, "color": C_BUS,   "speed_range": (2, 3)},
        "truck": {"w": 44, "h": 80, "color": C_TRUCK, "speed_range": (2, 3)},
    }

    def __init__(self, lane: int, vtype: Optional[str] = None, y_start: Optional[int] = None):
        self.lane  = lane
        self.vtype = vtype or random.choice(list(self.TYPES.keys()))
        cfg        = self.TYPES[self.vtype]
        self.w     = cfg["w"]
        self.h     = cfg["h"]
        self.color = cfg["color"]
        self.speed = random.uniform(*cfg["speed_range"])
        self.x     = LANE_CENTERS[lane] - self.w // 2
        self.y     = y_start if y_start is not None else random.randint(-HEIGHT, 0)

    def update(self):
        self.y += self.speed

    def is_off_screen(self):
        return self.y > HEIGHT + self.h

    def draw(self, frame):
        x1, y1 = int(self.x), int(self.y)
        x2, y2 = x1 + self.w, y1 + self.h
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.color, -1)
        # Windshield
        cv2.rectangle(frame, (x1 + 4, y1 + 6), (x2 - 4, y1 + 18), (180, 220, 255), -1)
        # Headlights
        cv2.circle(frame, (x1 + 8,  y1 + 5), 4, (230, 230, 180), -1)
        cv2.circle(frame, (x2 - 8, y1 + 5), 4, (230, 230, 180), -1)

    def in_lane_box(self):
        """Return centre-x for lane counting."""
        return int(self.y + self.h // 2)


class Ambulance:
    def __init__(self, lane: int):
        self.lane  = lane
        self.w, self.h = 44, 80
        self.speed = 6
        self.x     = LANE_CENTERS[lane] - self.w // 2
        self.y     = -self.h - 10
        self.blink = 0   # for flashing light

    def update(self):
        self.y    += self.speed
        self.blink = (self.blink + 1) % 20

    def is_off_screen(self):
        return self.y > HEIGHT + self.h

    def in_frame(self):
        return self.y > -self.h

    def draw(self, frame):
        x1, y1 = int(self.x), int(self.y)
        x2, y2 = x1 + self.w, y1 + self.h

        # Body — white
        cv2.rectangle(frame, (x1, y1), (x2, y2), (230, 230, 230), -1)
        # Red cross
        mid_x, mid_y = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.rectangle(frame, (mid_x - 3, mid_y - 12), (mid_x + 3, mid_y + 12), C_AMBULANCE, -1)
        cv2.rectangle(frame, (mid_x - 12, mid_y - 3), (mid_x + 12, mid_y + 3), C_AMBULANCE, -1)
        # Red stripe on top
        cv2.rectangle(frame, (x1, y1), (x2, y1 + 14), C_AMBULANCE, -1)
        # "AMBULANCE" text
        cv2.putText(frame, "AMB", (x1 + 2, y1 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_WHITE, 1)
        # Flashing beacon
        beacon_color = (0, 80, 255) if self.blink < 10 else (80, 80, 255)
        cv2.circle(frame, (mid_x, y1 - 5), 6, beacon_color, -1)
        # Outline
        cv2.rectangle(frame, (x1, y1), (x2, y2), C_AMBULANCE, 2)


# ── Signal state machine ───────────────────────────────────────────────────────

class SignalState:
    def __init__(self):
        self.green_lane    = 0
        self.timer         = 0
        self.durations     = [25, 35, 20, 30]   # pre-planned green times (frames * approx)
        self.emergency     = False
        self.emerg_lane    = None

    def update(self, lane_counts, amb_detected, amb_lane, frame_no):
        if amb_detected and amb_lane is not None:
            self.emergency  = True
            self.emerg_lane = amb_lane
            self.green_lane = amb_lane
            self.timer      = 0
            return

        self.emergency  = False
        self.emerg_lane = None

        self.timer += 1
        # Scheduled switch every ~90 frames
        if self.timer > 90:
            self.timer = 0
            # pick busiest lane (excluding current if possible)
            best = max(range(NUM_LANES), key=lambda i: lane_counts[i])
            self.green_lane = best

    def remaining(self, frame_no) -> int:
        base_time = 10 + max(0, 25 - self.timer)
        return max(0, base_time)


# ── Draw helpers ──────────────────────────────────────────────────────────────

def draw_road(frame):
    frame[:] = C_ROAD
    # Lane dividers
    for i in range(1, NUM_LANES):
        x = i * LANE_W
        for y in range(0, HEIGHT, 40):
            cv2.line(frame, (x, y), (x, y + 22), C_LANE_LINE, 2)


def draw_signal_overlay(frame, signal: SignalState, lane_counts, ambulance_active):
    """Bottom HUD bar."""
    hud_y = HEIGHT - 56
    cv2.rectangle(frame, (0, hud_y), (WIDTH, HEIGHT), C_DARK, -1)

    # Traffic light dots per lane
    for i in range(NUM_LANES):
        cx = LANE_W * i + LANE_W // 2
        is_green = (i == signal.green_lane)
        color = C_GREEN_SIG if is_green else C_RED_SIG

        # Mini signal housing
        cv2.rectangle(frame, (cx - 16, hud_y + 4), (cx + 16, hud_y + 52), (35, 35, 35), -1)
        cv2.circle(frame, (cx, hud_y + 14), 8, C_RED_SIG   if not is_green else (40, 40, 40), -1)
        cv2.circle(frame, (cx, hud_y + 29), 8, C_AMBER_SIG if not is_green else (40, 40, 40), -1)
        cv2.circle(frame, (cx, hud_y + 44), 8, color, -1)

        # Count label
        cv2.putText(frame, f"L{i+1}:{lane_counts[i]}",
                    (LANE_W * i + 4, hud_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1)

    # Active lane text
    if ambulance_active:
        txt   = f"🚨 AMBULANCE — LANE {signal.green_lane + 1} CLEARING"
        color = (60, 60, 255)
    else:
        txt   = f"GREEN: Lane {signal.green_lane + 1}  |  Highest Traffic Priority"
        color = C_GREEN_SIG

    cv2.putText(frame, txt, (10, hud_y - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)


def draw_lane_count_overlay(frame, lane_counts):
    for i in range(NUM_LANES):
        x = LANE_W * i + 4
        cv2.rectangle(frame, (x, 6), (x + 130, 30), (20, 20, 20), -1)
        cv2.putText(frame, f"Lane {i+1}: {lane_counts[i]} veh",
                    (x + 4, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1)


def draw_ambulance_banner(frame):
    """Flashing red banner at top."""
    cv2.rectangle(frame, (0, 0), (WIDTH, 38), (0, 0, 200), -1)
    cv2.putText(frame, "  AMBULANCE DETECTED  —  EMERGENCY OVERRIDE ACTIVE  ",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_WHITE, 2)


# ── Main generation loop ──────────────────────────────────────────────────────

def generate_demo():
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_FILE, fourcc, FPS, (WIDTH, HEIGHT))

    # Spawn initial vehicles spread across lanes
    vehicles: list[Vehicle] = []
    for lane in range(NUM_LANES):
        count = [5, 8, 3, 6][lane]    # different densities per lane
        for j in range(count):
            gap = HEIGHT // count
            vehicles.append(Vehicle(lane, y_start=j * gap - random.randint(0, gap)))

    # Ambulance enters at frame 150 (≈ 5 sec) in lane 2 (0-indexed)
    ambulance     = Ambulance(lane=2)
    amb_spawned   = False
    AMB_SPAWN_F   = FPS * 5      # 5 sec into video

    signal = SignalState()
    frame  = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    for f in range(TOTAL_FRAMES):
        draw_road(frame)

        # Spawn ambulance
        if f == AMB_SPAWN_F:
            amb_spawned = True

        # Update + draw vehicles
        for v in vehicles:
            v.update()
        vehicles = [v for v in vehicles if not v.is_off_screen()]

        # Respawn vehicles to keep lanes busy
        for lane in range(NUM_LANES):
            lane_vehs = [v for v in vehicles if v.lane == lane]
            if len(lane_vehs) < [5, 8, 3, 6][lane]:
                vehicles.append(Vehicle(lane, y_start=-random.randint(60, 200)))

        # Count vehicles per lane (only those visible in frame)
        lane_counts = [0] * NUM_LANES
        for v in vehicles:
            if 0 <= v.y <= HEIGHT:
                lane_counts[v.lane] += 1

        # Draw vehicles
        for v in vehicles:
            v.draw(frame)

        # Ambulance
        amb_in_frame = False
        if amb_spawned:
            ambulance.update()
            if ambulance.in_frame() and not ambulance.is_off_screen():
                ambulance.draw(frame)
                amb_in_frame = True
            if ambulance.is_off_screen():
                amb_spawned = False

        # Signal logic
        signal.update(lane_counts, amb_in_frame, ambulance.lane if amb_in_frame else None, f)

        # Overlays
        draw_lane_count_overlay(frame, lane_counts)
        draw_signal_overlay(frame, signal, lane_counts, amb_in_frame)

        if amb_in_frame:
            # Blink banner every 15 frames
            if (f // 15) % 2 == 0:
                draw_ambulance_banner(frame)

        out.write(frame)

    out.release()
    print(f"✅ Demo video saved: {OUTPUT_FILE}")
    print(f"   Duration: {DURATION_SEC}s  |  Resolution: {WIDTH}x{HEIGHT}  |  FPS: {FPS}")


if __name__ == "__main__":
    generate_demo()
