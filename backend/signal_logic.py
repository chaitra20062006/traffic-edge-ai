"""
signal_logic.py
---------------
Dynamic traffic signal controller.

Core rules:
  1. AMBULANCE OVERRIDE  – if an ambulance is detected in any lane,
     that lane immediately gets a green signal regardless of counts.
  2. HIGHEST COUNT FIRST – without an ambulance, the lane with the
     most vehicles gets green next.
  3. MIN GREEN TIME      – every lane is guaranteed at least 10 s.
  4. MAX GREEN TIME      – capped at 60 s to prevent starvation.
  5. MAX WAIT RULE       – a lane waiting > 120 s is promoted next.
  6. TIMER LOCK          – green duration is calculated ONCE when a
     lane turns green and is never updated mid-phase. Vehicles that
     arrive during an active phase are counted for the NEXT cycle only.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

# ── Constants ──────────────────────────────────────────────────────────────────
MIN_GREEN_TIME = 10          # seconds (floor)
MAX_GREEN_TIME = 60          # seconds (ceiling)
MAX_WAIT_TIME  = 120         # seconds before forced promotion
VEHICLE_TIME_WEIGHT = 1.0    # extra seconds of green per vehicle
NUM_LANES = 4


def congestion_level(count: int) -> str:
    """Map vehicle count → LOW / MEDIUM / HIGH."""
    if count <= 5:
        return "LOW"
    elif count <= 20:
        return "MEDIUM"
    else:
        return "HIGH"


def compute_green_time(vehicle_count: int) -> int:
    """Green time formula: min(10 + count, 60) seconds."""
    return min(int(MIN_GREEN_TIME + vehicle_count * VEHICLE_TIME_WEIGHT), MAX_GREEN_TIME)


@dataclass
class LaneState:
    """Per-lane bookkeeping."""
    vehicle_count:  int   = 0
    green_time:     int   = MIN_GREEN_TIME
    congestion:     str   = "LOW"
    wait_since:     float = field(default_factory=time.time)   # epoch when it last went red


class SignalController:
    """
    Manages which lane has the green light.

    Usage
    -----
    controller = SignalController(num_lanes=4)

    # Call this once per detection cycle (e.g., every ~0.5 s):
    controller.update(
        lane_counts=[3, 12, 0, 25],
        ambulance_detected=False,
        ambulance_lane=None,
    )

    # Read current state:
    state = controller.get_state()
    """

    def __init__(self, num_lanes: int = NUM_LANES):
        self.num_lanes    = num_lanes
        self.lanes        = [LaneState() for _ in range(num_lanes)]

        self.green_lane:      Optional[int] = 0            # currently active lane
        self.phase_start:     float         = time.time()  # epoch when current green started
        self.green_duration:  int           = MIN_GREEN_TIME
        self.emergency_lane:  Optional[int] = None         # ambulance lane (if any)

        # ── Timer Lock ────────────────────────────────────────────────────────
        # Stores the green time computed at the moment a lane turns green.
        # This value is FROZEN for the entire active phase — new vehicles
        # arriving in the active lane cannot extend the countdown.
        self.locked_green_time: int = MIN_GREEN_TIME

        # Give lane 0 an initial green
        self.lanes[0].wait_since = time.time()

    # ── Public ────────────────────────────────────────────────────────────────

    def update(
        self,
        lane_counts:        list[int],
        ambulance_detected: bool,
        ambulance_lane:     Optional[int],
    ):
        """
        Call this every detection cycle to feed new counts into the controller.
        The controller decides when to switch lanes.
        """
        now = time.time()

        # 1. Update per-lane vehicle counts and congestion for ALL lanes.
        #    TIMER LOCK: green_time is intentionally NOT updated for the
        #    currently active lane — new arrivals cannot extend its phase.
        #    The active lane's locked_green_time stays frozen until the
        #    phase ends and _switch_to() is called for the next lane.
        for i, count in enumerate(lane_counts):
            self.lanes[i].vehicle_count = count
            self.lanes[i].congestion    = congestion_level(count)
            if i != self.green_lane:
                # Pre-compute expected green time for non-active lanes
                # so _choose_next_lane() has up-to-date estimates.
                self.lanes[i].green_time = compute_green_time(count)
            # Active lane's green_time is left unchanged (locked).

        # 2. Handle ambulance emergency override
        if ambulance_detected and ambulance_lane is not None:
            if self.green_lane != ambulance_lane:
                self._switch_to(ambulance_lane, now)
            self.emergency_lane = ambulance_lane
            return   # Don't do normal scheduling while emergency active

        # Clear emergency once ambulance is gone
        self.emergency_lane = None

        # 3. Check if current green phase has expired (uses locked timer)
        elapsed = now - self.phase_start
        if elapsed >= self.green_duration:
            next_lane = self._choose_next_lane(now)
            self._switch_to(next_lane, now)

    def get_state(self) -> dict:
        """Return a JSON-serialisable snapshot of the current signal state."""
        now = time.time()
        elapsed = now - self.phase_start
        # time_remaining is derived from locked_green_time — never increases mid-phase
        remaining = max(0, self.green_duration - elapsed)

        return {
            "green_lane":         self.green_lane,
            "time_remaining":     round(remaining, 1),
            "locked_green_time":  self.locked_green_time,   # frozen phase duration
            "emergency_active":   self.emergency_lane is not None,
            "emergency_lane":     self.emergency_lane,
            "lanes": [
                {
                    "lane_id":       i,
                    "vehicle_count": self.lanes[i].vehicle_count,
                    "congestion":    self.lanes[i].congestion,
                    # For the active lane: show locked (frozen) green time.
                    # For waiting lanes: show estimated next green time.
                    "green_time":    self.locked_green_time
                                     if i == self.green_lane
                                     else self.lanes[i].green_time,
                    "is_green":      i == self.green_lane,
                    "wait_time":     round(now - self.lanes[i].wait_since, 1)
                                        if i != self.green_lane else 0.0,
                }
                for i in range(self.num_lanes)
            ],
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _switch_to(self, lane_idx: int, now: float):
        """
        Switch the green light to lane_idx.

        TIMER LOCK: green duration is computed HERE, once, from the lane's
        current vehicle count. It is stored in both self.green_duration
        (used for expiry checks) and self.locked_green_time (exposed via
        get_state). Neither value will change until the next _switch_to call.
        """
        if self.green_lane is not None:
            # Start the wait-time clock for the lane that just went red
            self.lanes[self.green_lane].wait_since = now

        # Compute and LOCK the green time using the vehicle count at this instant.
        # Any vehicles that arrive AFTER this point will only influence the NEXT cycle.
        locked_time = compute_green_time(self.lanes[lane_idx].vehicle_count)

        self.green_lane        = lane_idx
        self.phase_start       = now
        self.green_duration    = locked_time   # frozen — never modified mid-phase
        self.locked_green_time = locked_time   # exposed in get_state()

        # Also freeze the lane's green_time field so get_state() stays consistent
        self.lanes[lane_idx].green_time = locked_time

        print(
            f"[Signal] ▶ GREEN → Lane {lane_idx + 1} "
            f"({self.lanes[lane_idx].vehicle_count} veh, "
            f"{self.green_duration}s) [TIMER LOCKED]"
        )

    def _choose_next_lane(self, now: float) -> int:
        """
        Select the next lane to receive green:
        - Any lane that has been waiting > MAX_WAIT_TIME gets priority first.
        - Otherwise, pick the lane with the highest vehicle count.
        - Ties broken by longest wait time.
        """
        candidates = [i for i in range(self.num_lanes) if i != self.green_lane]

        # Promote over-waiting lanes first
        overdue = [
            i for i in candidates
            if (now - self.lanes[i].wait_since) >= MAX_WAIT_TIME
        ]
        if overdue:
            # Among overdue, pick highest count
            return max(overdue, key=lambda i: self.lanes[i].vehicle_count)

        # Normal: highest vehicle count wins
        return max(
            candidates,
            key=lambda i: (
                self.lanes[i].vehicle_count,
                now - self.lanes[i].wait_since,   # tiebreak: longer wait
            ),
        )
