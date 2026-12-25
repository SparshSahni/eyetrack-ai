"""
EyeTrack AI — Exam Proctor (single file)

Everything lives in this one file: the decision engine, the live proctor,
replay/evaluation and scoring.

Requirements
    pip install opencv-python mediapipe numpy        (certifi optional)

LIVE PROCTORING
    python eyetrack_proctor.py            exam mode: only [q] works
    python eyetrack_proctor.py --dev      also [c] recalibrate and [r] full reset
  Every event is appended to logs/session_<id>.jsonl; evidence frames go to evidence/.

REPLAY / EVALUATION  (score recorded videos with the SAME pipeline)
    python eyetrack_proctor.py --replay clip1.mp4 clip2.mp4 --bounds-from-log logs/session_X.jsonl
    python eyetrack_proctor.py --replay normal.mp4 --bounds bounds.json
    python eyetrack_proctor.py --replay clip.mp4 --bounds-from-log ... --timeline out.csv --json report.json

  Labels (optional): <video-stem>.labels.json next to each video, or --labels FILE
  for a single video. Times are seconds of video time:

      {"segments": [
        {"start": 6.0,  "end": 10.0, "label": "look_away"},
        {"start": 15.0, "end": 19.0, "label": "phone"},
        {"start": 24.0, "end": 28.0, "label": "person"}
      ]}

  Anything outside a labelled segment counts as normal behaviour, so any warning
  there is a false positive. Gaze bounds must come from a live calibration of the
  SAME person / camera / seat (--bounds-from-log or --bounds); otherwise generic
  defaults are used and results are only indicative.

  What to record: several minutes of NORMAL behaviour (reading, thinking, blinking,
  glasses glare) plus SCRIPTED violations with known timestamps (look away
  left/right/up/down 3-5 s, phone in view, a second person walking in).
  Record with a camera app (unmirrored file); replay mirrors frames like the live
  app. Use --no-flip if your video is already mirrored.

Engine behaviour (see StrikeEngine)
  * One strike per violation episode (phone / extra person / look-away).
  * Time-based persistence, zone debounce, blinks hold the previous zone.
  * live_risk vs peak_risk; the "risk reached 100" strike re-arms after risk decays.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np


# ===========================================================================
# PART 1 - Decision engine (pure logic: no OpenCV / MediaPipe calls)
# ===========================================================================
ON_SCREEN = "ON_SCREEN"
NO_FACE = "NO_FACE"


@dataclass(frozen=True)
class EngineConfig:
    max_warnings: int = 3
    look_away_grace_sec: float = 1.5      # continuous off-screen time before a strike
    return_to_screen_sec: float = 0.5     # on-screen time that ends a look-away episode
    warning_cooldown_sec: float = 3.0     # minimum gap between any two strikes
    temporal_window_sec: float = 45.0
    zone_debounce_sec: float = 0.15       # a zone must persist this long to count
    phone_on_sec: float = 0.25            # phone must be seen this long to count
    person_on_sec: float = 0.25           # >1 person must be seen this long to count
    object_clear_sec: float = 1.0         # phone/person must be absent this long to end episode
    risk_rearm_below: int = 50            # live risk must drop to this to re-arm the risk strike
    max_dt_sec: float = 0.5               # cap per-frame dt (camera stalls)


@dataclass(frozen=True)
class StrikeEvent:
    kind: str            # "phone" | "person" | "look_away" | "risk"
    reason: str
    warning_number: int
    cancelled: bool


class Debounced:
    """Boolean signal that turns on after `on_sec` of continuous truth and
    turns off after `off_sec` of continuous falsehood. Short dropouts in either
    direction are ignored."""

    def __init__(self, on_sec: float, off_sec: float) -> None:
        self.on_sec = on_sec
        self.off_sec = off_sec
        self.active = False
        self._true_since: float | None = None
        self._false_since: float | None = None

    @property
    def since(self) -> float | None:
        """Start of the current episode (None when no episode is in progress)."""
        return self._true_since

    def update(self, t: float, raw: bool) -> None:
        if raw:
            self._false_since = None
            if self._true_since is None:
                self._true_since = t
            if not self.active and (t - self._true_since) >= self.on_sec:
                self.active = True
        else:
            if self._false_since is None:
                self._false_since = t
            if (t - self._false_since) >= self.off_sec:
                self._true_since = None
                self.active = False


class StrikeEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.cfg = config or EngineConfig()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        c = self.cfg
        self.warnings = 0
        self.cancelled = False
        self.cancel_reason = ""
        self.live_risk = 0
        self.peak_risk = 0
        self.max_same_zone = 0
        self.zone = ON_SCREEN

        self._cand_zone: str | None = None
        self._cand_since = 0.0
        self._prev_t: float | None = None
        self._last_warning_t = -math.inf
        self._risk_armed = True
        self._transitions: deque[tuple[float, str]] = deque()
        self._offscreen: deque[tuple[float, float]] = deque()
        self._phone = Debounced(c.phone_on_sec, c.object_clear_sec)
        self._person = Debounced(c.person_on_sec, c.object_clear_sec)
        self._away = Debounced(c.look_away_grace_sec, c.return_to_screen_sec)
        self._struck = {"phone": False, "person": False, "look_away": False}

    # ------------------------------------------------------------- properties
    @property
    def phone_active(self) -> bool:
        return self._phone.active

    @property
    def person_active(self) -> bool:
        return self._person.active

    def away_elapsed(self, t: float) -> float:
        since = self._away.since
        if since is None or self.zone == ON_SCREEN:
            return 0.0
        return max(0.0, t - since)

    # ----------------------------------------------------------------- update
    def update(
        self,
        t: float,
        zone: str | None,
        phone_seen: bool,
        people_count: int,
        gaze_enabled: bool = True,
    ) -> list[StrikeEvent]:
        """Advance the engine by one frame.

        t            monotonic seconds
        zone         ON_SCREEN / OFF_* / NO_FACE, or None to hold the previous zone (blink)
        phone_seen   a phone passed the per-frame filters this frame
        people_count number of persons passing the per-frame filters
        gaze_enabled False while recalibrating: gaze is ignored, phone/person still checked
        """
        if self.cancelled:
            return []
        c = self.cfg

        dt = 0.0 if self._prev_t is None else min(max(t - self._prev_t, 0.0), c.max_dt_sec)
        self._prev_t = t

        if not gaze_enabled:
            zone = ON_SCREEN
        self._commit_zone(t, zone)

        self._phone.update(t, phone_seen)
        self._person.update(t, people_count > 1)
        self._away.update(t, self.zone != ON_SCREEN)

        if not self._phone.active:
            self._struck["phone"] = False
        if not self._person.active:
            self._struck["person"] = False
        if not self._away.active:
            self._struck["look_away"] = False

        # ---- temporal window ------------------------------------------------
        if self.zone != ON_SCREEN:
            self._offscreen.append((t, dt))
        cutoff = t - c.temporal_window_sec
        while self._transitions and self._transitions[0][0] < cutoff:
            self._transitions.popleft()
        while self._offscreen and self._offscreen[0][0] < cutoff:
            self._offscreen.popleft()

        off_sec = sum(d for _, d in self._offscreen)
        off_pct = min(1.0, off_sec / c.temporal_window_sec)
        counts = Counter(z for _, z in self._transitions)
        self.max_same_zone = max(counts.values(), default=0)
        sustained = self.away_elapsed(t)

        risk = (
            off_pct * 80.0
            + max(0, self.max_same_zone - 1) * 10.0
            + min(20.0, sustained * 5.0)
            + (50.0 if self._phone.active else 0.0)
            + (50.0 if self._person.active else 0.0)
        )
        self.live_risk = int(min(100, risk))
        self.peak_risk = max(self.peak_risk, self.live_risk)

        # ---- strikes: phone > extra person > look-away > risk ---------------
        events: list[StrikeEvent] = []
        cooldown_ok = (t - self._last_warning_t) >= c.warning_cooldown_sec

        direct: tuple[str, str] | None = None
        if cooldown_ok:
            candidates = (
                ("phone", self._phone.active, "Cell phone visible in camera frame"),
                ("person", self._person.active, "Another person detected in camera frame"),
                ("look_away", self._away.active, self._away_reason()),
            )
            for kind, active, reason in candidates:
                if active and not self._struck[kind]:
                    direct = (kind, reason)
                    break

        if direct is not None:
            kind, reason = direct
            self._struck[kind] = True
            events.append(self._strike(t, kind, reason))
            if self.live_risk >= 100:
                self._risk_armed = False   # this strike already covers the high risk

        if self.live_risk <= c.risk_rearm_below:
            self._risk_armed = True

        if (
            direct is None
            and not self.cancelled
            and self.live_risk >= 100
            and self._risk_armed
            and cooldown_ok
        ):
            self._risk_armed = False
            events.append(self._strike(t, "risk", "Risk score reached 100"))

        return events

    # ---------------------------------------------------------------- helpers
    def _away_reason(self) -> str:
        if self.zone == NO_FACE:
            return "Face not detected in frame"
        return f"Gaze in {self.zone}"

    def _commit_zone(self, t: float, zone: str | None) -> None:
        if zone is None:           # blink / unknown: hold the previous zone
            return
        if zone == self.zone:
            self._cand_zone = None
            return
        if zone != self._cand_zone:
            self._cand_zone = zone
            self._cand_since = t
        if (t - self._cand_since) >= self.cfg.zone_debounce_sec:
            self.zone = zone
            self._cand_zone = None
            if zone != ON_SCREEN:
                self._transitions.append((t, zone))

    def _strike(self, t: float, kind: str, reason: str) -> StrikeEvent:
        self.warnings += 1
        self._last_warning_t = t
        cancelled = self.warnings >= self.cfg.max_warnings
        if cancelled:
            self.cancelled = True
            self.cancel_reason = f"{self.cfg.max_warnings} warnings ({reason})"
            self.live_risk = 100
            self.peak_risk = 100
        return StrikeEvent(kind, reason, self.warnings, cancelled)


# ===========================================================================
# PART 2 - Scoring for replay runs (pure logic)
# ===========================================================================
VIOLATION_LABELS = ("look_away", "phone", "person")
COMPATIBLE_KINDS = {
    "look_away": {"look_away", "risk"},
    "phone": {"phone"},
    "person": {"person"},
}


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    label: str


def load_segments(path: Path | str) -> list[Segment]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments: list[Segment] = []
    for i, s in enumerate(data.get("segments", [])):
        label = s["label"]
        start, end = float(s["start"]), float(s["end"])
        if label != "normal" and label not in VIOLATION_LABELS:
            raise ValueError(f"segment {i}: unknown label {label!r} (use {VIOLATION_LABELS} or 'normal')")
        if end <= start:
            raise ValueError(f"segment {i}: end must be after start")
        if label in VIOLATION_LABELS:
            segments.append(Segment(start, end, label))
    return sorted(segments, key=lambda s: s.start)


def _violation_seconds(segments: list[Segment], duration: float) -> float:
    """Total length of the union of violation segments, clamped to the video."""
    total, cur_end = 0.0, 0.0
    for s in sorted(segments, key=lambda s: s.start):
        start, end = max(0.0, s.start), min(duration, s.end)
        if end <= start:
            continue
        start = max(start, cur_end)
        if end > start:
            total += end - start
            cur_end = end
    return total


def score_strikes(
    strikes: list[tuple[float, str, str]],
    segments: list[Segment],
    duration: float,
    tolerance: float = 2.0,
) -> dict:
    """strikes: [(time_sec, kind, reason), ...]"""
    matched: dict[int, float] = {}           # segment index -> strike time
    false_positives: list[dict] = []
    extras: list[dict] = []

    for t, kind, reason in sorted(strikes, key=lambda x: x[0]):
        placed = False
        in_matched_segment = False
        for i, seg in enumerate(segments):
            if kind not in COMPATIBLE_KINDS[seg.label]:
                continue
            if not (seg.start <= t <= seg.end + tolerance):
                continue
            if i in matched:
                in_matched_segment = True
                continue
            matched[i] = t
            placed = True
            break
        if placed:
            continue
        row = {"time": round(t, 2), "kind": kind, "reason": reason}
        (extras if in_matched_segment else false_positives).append(row)

    tp = len(matched)
    fn = len(segments) - tp
    fp = len(false_positives)
    latencies = [t - segments[i].start for i, t in matched.items()]
    normal_sec = max(0.0, duration - _violation_seconds(segments, duration))

    return {
        "duration_sec": round(duration, 2),
        "normal_sec": round(normal_sec, 2),
        "segments": len(segments),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "extra": len(extras),
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "recall": (tp / len(segments)) if segments else None,
        "fp_per_hour_normal": (fp / normal_sec * 3600.0) if normal_sec > 0 else None,
        "latency_mean_sec": (sum(latencies) / len(latencies)) if latencies else None,
        "latency_max_sec": max(latencies) if latencies else None,
        "missed": [
            {"start": s.start, "end": s.end, "label": s.label}
            for i, s in enumerate(segments) if i not in matched
        ],
        "false_positives": false_positives,
        "extras": extras,
    }


def aggregate_results(results: list[dict]) -> dict:
    """Combine per-video results by summing counts and recomputing the ratios."""
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    segs = sum(r["segments"] for r in results)
    normal = sum(r["normal_sec"] for r in results)
    lat = [r["latency_mean_sec"] for r in results if r["latency_mean_sec"] is not None]
    return {
        "videos": len(results),
        "duration_sec": round(sum(r["duration_sec"] for r in results), 2),
        "normal_sec": round(normal, 2),
        "segments": segs,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "extra": sum(r["extra"] for r in results),
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "recall": (tp / segs) if segs else None,
        "fp_per_hour_normal": (fp / normal * 3600.0) if normal > 0 else None,
        "latency_mean_sec": (sum(lat) / len(lat)) if lat else None,
    }


# ===========================================================================
# PART 3 - Live proctor: gaze, detection, logging, calibration UI
# ===========================================================================
# ---------------------------------------------------------------------------
# Configuration & Thresholds
# ---------------------------------------------------------------------------
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
FACE_MODEL_PATH = Path(__file__).with_name("face_landmarker.task")

OBJECT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
)
OBJECT_MODEL_PATH = Path(__file__).with_name("efficientdet_lite0.tflite")
MIN_MODEL_BYTES = 100_000     # anything smaller is a truncated / error-page download

LOG_DIR = Path(__file__).with_name("logs")
EVIDENCE_DIR = Path(__file__).with_name("evidence")

EXAM_WINDOW = "EyeTrack AI - Exam Proctor"
CALIB_WINDOW = "EyeTrack AI - Calibration"

# Calibration (dots are drawn fullscreen, so fractions map to the real monitor)
CALIB_POINTS = [
    ("CENTER", 0.50, 0.50),
    ("TOP-LEFT", 0.12, 0.12),
    ("TOP-RIGHT", 0.88, 0.12),
    ("BOTTOM-LEFT", 0.12, 0.88),
    ("BOTTOM-RIGHT", 0.88, 0.88),
]
CALIB_HOLD_FRAMES = 20          # steady on-target frames needed to lock each dot
CALIB_STEADY_STD_MAX = 0.035    # max gaze jitter while locking a dot
CALIB_MARGIN = 0.04
CALIB_MIN_H_DISPLACEMENT = 0.03  # corner dots must be this far (horizontally) from centre gaze
MIN_BOUNDS_WIDTH = 0.14          # reject calibrations narrower than this (h_max - h_min)
MIN_BOUNDS_HEIGHT = 0.10         # reject calibrations shorter than this (v_max - v_min)
GAZE_SMOOTH_FRAMES = 5           # median filter over this many frames

# Blink filtering (capped so looking down at a lap cannot bypass gaze)
EAR_THRESHOLD = 0.20
BLINK_MAX_DURATION = 0.40

# Per-frame object filters (temporal persistence lives in EngineConfig)
PHONE_SCORE_THRESHOLD = 0.38
PHONE_MAX_AREA_RATIO = 0.45
PERSON_SCORE_THRESHOLD = 0.45

# MediaPipe 478-point Face Landmarker indices
LEFT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]

LEFT_EYE_CORNERS = (33, 133)
LEFT_EYE_LIDS = (159, 145)
LEFT_IRIS_CENTER = 468

RIGHT_EYE_CORNERS = (362, 263)
RIGHT_EYE_LIDS = (386, 374)
RIGHT_IRIS_CENTER = 473


# ---------------------------------------------------------------------------
# Model setup & audio
# ---------------------------------------------------------------------------
def _download(url: str, dest: Path) -> None:
    try:
        import certifi  # type: ignore

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=60) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)
    except Exception:
        # --fail: never save an HTML error page as the model
        subprocess.run(["curl", "--fail", "-L", "-o", str(dest), url], check=True)


def ensure_model(model_path: Path, url: str) -> Path:
    """Download a model atomically: write to .part, validate size, then rename."""
    if model_path.exists() and model_path.stat().st_size >= MIN_MODEL_BYTES:
        return model_path

    print(f"Downloading {model_path.name} ...")
    tmp = model_path.with_name(model_path.name + ".part")
    try:
        _download(url, tmp)
        if tmp.stat().st_size < MIN_MODEL_BYTES:
            raise RuntimeError(f"Downloaded {model_path.name} is too small; download failed.")
        os.replace(tmp, model_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"Saved {model_path.name}.")
    return model_path


def play_warning_beep() -> None:
    """Play an alert sound (macOS / Windows), falling back to the terminal bell."""
    try:
        if sys.platform == "darwin":
            for candidate in ("Sosumi.aiff", "Basso.aiff", "Ping.aiff"):
                sound = Path(f"/System/Library/Sounds/{candidate}")
                if sound.exists():
                    subprocess.Popen(
                        ["afplay", str(sound)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
        elif sys.platform.startswith("win"):
            import winsound

            winsound.MessageBeep(winsound.MB_ICONHAND)
            return
    except Exception:
        pass
    print("\a", end="", flush=True)


# ---------------------------------------------------------------------------
# Geometry & gaze helpers
# ---------------------------------------------------------------------------
def landmark_to_px(landmark, width: int, height: int) -> np.ndarray:
    return np.array([landmark.x * width, landmark.y * height], dtype=np.float32)


def compute_ear(landmarks, indices: list[int], width: int, height: int) -> float:
    pts = [landmark_to_px(landmarks[i], width, height) for i in indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    return float((v1 + v2) / (2.0 * max(horiz, 1e-6)))


def compute_gaze_ratios(
    landmarks,
    corners: tuple[int, int],
    lids: tuple[int, int],
    iris_idx: int,
    width: int,
    height: int,
) -> tuple[float, float, tuple[int, int]]:
    """Return (horizontal_ratio, vertical_ratio, iris_px_coords)."""
    c1 = landmark_to_px(landmarks[corners[0]], width, height)
    c2 = landmark_to_px(landmarks[corners[1]], width, height)
    top = landmark_to_px(landmarks[lids[0]], width, height)
    bot = landmark_to_px(landmarks[lids[1]], width, height)
    iris = landmark_to_px(landmarks[iris_idx], width, height)

    x_min, x_max = min(c1[0], c2[0]), max(c1[0], c2[0])
    y_min, y_max = min(top[1], bot[1]), max(top[1], bot[1])

    h_ratio = float((iris[0] - x_min) / max(x_max - x_min, 1e-6))
    v_ratio = float((iris[1] - y_min) / max(y_max - y_min, 1e-6))
    return h_ratio, v_ratio, (int(iris[0]), int(iris[1]))


@dataclass
class GazeMeasurement:
    h: float
    v: float
    ear: float
    l_iris: tuple[int, int]
    r_iris: tuple[int, int]


def measure_gaze(face_results, width: int, height: int) -> GazeMeasurement | None:
    if not face_results.face_landmarks:
        return None
    lm = face_results.face_landmarks[0]
    ear = (
        compute_ear(lm, LEFT_EYE_EAR_IDX, width, height)
        + compute_ear(lm, RIGHT_EYE_EAR_IDX, width, height)
    ) / 2.0
    lh, lv, l_px = compute_gaze_ratios(lm, LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS_CENTER, width, height)
    rh, rv, r_px = compute_gaze_ratios(lm, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER, width, height)
    return GazeMeasurement((lh + rh) / 2.0, (lv + rv) / 2.0, ear, l_px, r_px)


class GazeSmoother:
    """Median filter over the last N (h, v) samples to stop jitter at zone bounds."""

    def __init__(self, size: int) -> None:
        self._buf: deque[tuple[float, float]] = deque(maxlen=size)

    def update(self, h: float, v: float) -> tuple[float, float]:
        self._buf.append((h, v))
        med = np.median(np.array(self._buf), axis=0)
        return float(med[0]), float(med[1])

    def clear(self) -> None:
        self._buf.clear()


def is_gaze_on_calib_target(
    target_name: str,
    h_ratio: float,
    v_ratio: float,
    center_ref: tuple[float, float] | None,
) -> bool:
    """Verify the student's gaze is directed toward the current calibration dot."""
    if target_name == "CENTER" or center_ref is None:
        return (0.35 <= h_ratio <= 0.65) and (0.20 <= v_ratio <= 0.80)

    ref_h, ref_v = center_ref
    d = CALIB_MIN_H_DISPLACEMENT
    if target_name == "TOP-LEFT":
        return h_ratio < (ref_h - d) and v_ratio <= (ref_v + 0.08)
    if target_name == "TOP-RIGHT":
        return h_ratio > (ref_h + d) and v_ratio <= (ref_v + 0.08)
    if target_name == "BOTTOM-LEFT":
        return h_ratio < (ref_h - d) and v_ratio >= (ref_v - 0.03)
    if target_name == "BOTTOM-RIGHT":
        return h_ratio > (ref_h + d) and v_ratio >= (ref_v - 0.03)
    return True


def classify_gaze_zone(h_ratio: float, v_ratio: float, bounds: dict[str, float]) -> str:
    if h_ratio < bounds["h_min"]:
        return "OFF_LEFT"
    if h_ratio > bounds["h_max"]:
        return "OFF_RIGHT"
    if v_ratio < bounds["v_min"]:
        return "OFF_UP"
    if v_ratio > bounds["v_max"]:
        return "OFF_DOWN"
    return ON_SCREEN


def compute_calibrated_bounds(calib_samples: dict[str, list[tuple[float, float]]]) -> dict[str, float]:
    tl = np.median(calib_samples["TOP-LEFT"], axis=0)
    tr = np.median(calib_samples["TOP-RIGHT"], axis=0)
    bl = np.median(calib_samples["BOTTOM-LEFT"], axis=0)
    br = np.median(calib_samples["BOTTOM-RIGHT"], axis=0)
    return {
        "h_min": float(min(tl[0], bl[0])) - CALIB_MARGIN,
        "h_max": float(max(tr[0], br[0])) + CALIB_MARGIN,
        "v_min": float(min(tl[1], tr[1])) - CALIB_MARGIN,
        "v_max": float(max(bl[1], br[1])) + CALIB_MARGIN,
    }


def validate_bounds(bounds: dict[str, float]) -> tuple[bool, str]:
    """Reject calibrations where the eyes barely moved (sloppy or gamed calibration)."""
    width = bounds["h_max"] - bounds["h_min"]
    height = bounds["v_max"] - bounds["v_min"]
    if width < MIN_BOUNDS_WIDTH:
        return False, f"horizontal range too small ({width:.2f} < {MIN_BOUNDS_WIDTH})"
    if height < MIN_BOUNDS_HEIGHT:
        return False, f"vertical range too small ({height:.2f} < {MIN_BOUNDS_HEIGHT})"
    return True, ""


class GazeTracker:
    """Per-frame gaze -> zone, with blink hold and median smoothing.

    Shared by the live loop and replay.py so both behave identically.
    step() returns (zone, blinking):
      zone = NO_FACE            no face this frame
      zone = None               blink: caller should hold the previous zone
      zone = ON_SCREEN / OFF_*  classified from the smoothed gaze
    """

    def __init__(
        self,
        bounds: dict[str, float],
        smooth_frames: int = GAZE_SMOOTH_FRAMES,
        ear_threshold: float = EAR_THRESHOLD,
        blink_max_sec: float = BLINK_MAX_DURATION,
    ) -> None:
        self.bounds = bounds
        self.ear_threshold = ear_threshold
        self.blink_max_sec = blink_max_sec
        self._smoother = GazeSmoother(smooth_frames)
        self._eye_closed_start: float | None = None

    def reset(self) -> None:
        self._smoother.clear()
        self._eye_closed_start = None

    def step(self, gaze: GazeMeasurement | None, now: float) -> tuple[str | None, bool]:
        if gaze is None:
            self.reset()
            return NO_FACE, False

        blinking = False
        if gaze.ear < self.ear_threshold:
            if self._eye_closed_start is None:
                self._eye_closed_start = now
            blinking = (now - self._eye_closed_start) < self.blink_max_sec
        else:
            self._eye_closed_start = None

        if blinking:
            return None, True            # hold previous zone through a blink

        sh, sv = self._smoother.update(gaze.h, gaze.v)
        return classify_gaze_zone(sh, sv, self.bounds), False


# ---------------------------------------------------------------------------
# Object detection
# ---------------------------------------------------------------------------
def detect_objects(detector, mp_image, ts_ms: int, width: int, height: int):
    """Return (phone_boxes, person_boxes) after per-frame score / size filters."""
    results = detector.detect_for_video(mp_image, ts_ms)
    frame_area = float(width * height)
    phones: list[tuple[int, int, int, int, float]] = []
    people: list[tuple[int, int, int, int, float]] = []
    for det in results.detections:
        if not det.categories:
            continue
        cat = det.categories[0]
        b = det.bounding_box
        box = (b.origin_x, b.origin_y, b.width, b.height, cat.score)
        if cat.category_name == "cell phone" and cat.score >= PHONE_SCORE_THRESHOLD:
            if (b.width * b.height) / max(frame_area, 1.0) <= PHONE_MAX_AREA_RATIO:
                phones.append(box)
        elif cat.category_name == "person" and cat.score >= PERSON_SCORE_THRESHOLD:
            people.append(box)
    return phones, people


def draw_detections(frame: np.ndarray, phones, people) -> None:
    for x, y, bw, bh, score in phones:
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
        cv2.putText(frame, f"CELL PHONE ({score:.2f})", (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    if len(people) > 1:
        for x, y, bw, bh, _ in people:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 140, 0), 2)
        cv2.putText(frame, f"PEOPLE IN FRAME: {len(people)}", (16, 168),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)


# ---------------------------------------------------------------------------
# Logging & evidence
# ---------------------------------------------------------------------------
class EventLogger:
    """Append-only JSONL log, flushed and fsynced per event so a crash loses nothing."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.session_id = time.strftime("%Y%m%d_%H%M%S")
        self.path = directory / f"session_{self.session_id}.jsonl"
        self.summary_path = directory / f"session_{self.session_id}_summary.json"
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, event_type: str, reason: str = "", **fields) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": event_type,
            "reason": reason,
        }
        entry.update({k: v for k, v in fields.items() if v is not None})
        self._fh.write(json.dumps(entry) + "\n")
        self._fh.flush()
        try:
            os.fsync(self._fh.fileno())
        except OSError:
            pass

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def save_evidence(raw_bgr: np.ndarray, annotated_bgr: np.ndarray, evidence_dir: Path, tag: str) -> dict:
    """Save the untouched camera frame and the annotated (mirrored) frame."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    paths = {}
    for name, img in (("raw", raw_bgr), ("annotated", annotated_bgr)):
        p = evidence_dir / f"{tag}_{ts}_{name}.jpg"
        cv2.imwrite(str(p), img)
        paths[f"{name}_image"] = str(p)
    return paths


# ---------------------------------------------------------------------------
# Fullscreen calibration UI
# ---------------------------------------------------------------------------
def get_screen_size() -> tuple[int, int]:
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return 1280, 720


def open_calibration_window() -> None:
    cv2.namedWindow(CALIB_WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(CALIB_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def close_calibration_window() -> None:
    cv2.destroyWindow(CALIB_WINDOW)
    cv2.waitKey(1)


def _put_centered(canvas: np.ndarray, text: str, y: int, scale: float, color, thickness: int) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(8, (canvas.shape[1] - tw) // 2)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_calibration_canvas(
    frame: np.ndarray,
    screen_w: int,
    screen_h: int,
    target_xy: tuple[float, float],
    progress: float,
    title: str,
    message: str,
    message_color,
    notice: str,
) -> np.ndarray:
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

    # Small camera preview, bottom centre (clear of every calibration dot)
    pw = min(240, screen_w // 4)
    ph = int(frame.shape[0] * pw / frame.shape[1])
    if ph + 24 < screen_h:
        y0 = screen_h - ph - 24
        x0 = (screen_w - pw) // 2
        canvas[y0:y0 + ph, x0:x0 + pw] = cv2.resize(frame, (pw, ph))

    cx, cy = int(target_xy[0] * screen_w), int(target_xy[1] * screen_h)
    cv2.circle(canvas, (cx, cy), 32, (90, 90, 90), 3)
    if progress > 0:
        cv2.ellipse(canvas, (cx, cy), (32, 32), -90, 0, int(360 * progress), (60, 220, 90), 5)
    cv2.circle(canvas, (cx, cy), 10, (0, 0, 255), -1)

    _put_centered(canvas, title, 56, 0.9, (255, 255, 255), 2)
    _put_centered(canvas, message, 96, 0.7, message_color, 2)
    if notice:
        _put_centered(canvas, notice, 136, 0.7, (0, 140, 255), 2)
    return canvas


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def create_detectors():
    """Download models if needed and build the face and object detectors (VIDEO mode)."""
    face_model_path = ensure_model(FACE_MODEL_PATH, FACE_MODEL_URL)
    object_model_path = ensure_model(OBJECT_MODEL_PATH, OBJECT_MODEL_URL)

    face_landmarker = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    object_detector = mp_vision.ObjectDetector.create_from_options(
        mp_vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(object_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            score_threshold=min(PHONE_SCORE_THRESHOLD, PERSON_SCORE_THRESHOLD),
            category_allowlist=["cell phone", "person"],
            max_results=6,
        )
    )
    return face_landmarker, object_detector


def run_live(dev_mode: bool) -> None:

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions.")

    face_landmarker, object_detector = create_detectors()

    screen_w, screen_h = get_screen_size()
    engine = StrikeEngine()
    logger = EventLogger(LOG_DIR)
    tracker: GazeTracker | None = None      # created once calibration succeeds

    # Calibration state
    gaze_bounds: dict[str, float] = {}
    exam_started = False
    calibrating = True
    cal_window_open = False
    calib_idx = 0
    calib_samples: dict[str, list[tuple[float, float]]] = {p[0]: [] for p in CALIB_POINTS}
    calib_hold_buffer: deque[tuple[float, float]] = deque(maxlen=CALIB_HOLD_FRAMES)
    calib_center_ref: tuple[float, float] | None = None
    calib_notice = ""
    calib_notice_until = 0.0

    # Session counters
    last_ts_ms = -1
    total_warnings_issued = 0
    resets = 0
    recalibrations = 0
    session_peak = 0

    def log_state(event_type: str, reason: str, zone: str, evidence: dict | None = None) -> None:
        logger.log(
            event_type,
            reason,
            zone=zone,
            risk_score=engine.live_risk,
            peak_risk=engine.peak_risk,
            warnings=engine.warnings,
            evidence=evidence,
        )

    def reset_calibration_state() -> None:
        nonlocal calib_idx, calib_samples, calib_center_ref
        calib_idx = 0
        calib_samples = {p[0]: [] for p in CALIB_POINTS}
        calib_hold_buffer.clear()
        calib_center_ref = None

    logger.log("SESSION_START", mode="dev" if dev_mode else "exam")
    print(f"Session log: {logger.path}  (mode: {'dev' if dev_mode else 'exam'})")

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                log_state("CAMERA_LOST", "Camera frame could not be read", engine.zone)
                print("Camera lost - ending session.")
                break

            frame = cv2.flip(raw_frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.monotonic()
            ts_ms = max(int(now * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            face_results = face_landmarker.detect_for_video(mp_image, ts_ms)
            gaze = measure_gaze(face_results, w, h)
            if gaze is not None:
                cv2.circle(frame, gaze.l_iris, 3, (255, 200, 0), -1)
                cv2.circle(frame, gaze.r_iris, 3, (255, 200, 0), -1)

            # Phone / extra-person detection keeps running during any recalibration
            phone_boxes: list = []
            person_boxes: list = []
            if exam_started:
                phone_boxes, person_boxes = detect_objects(object_detector, mp_image, ts_ms, w, h)
                draw_detections(frame, phone_boxes, person_boxes)

            # ---- gaze -> zone (exam only) -----------------------------------
            blinking = False
            zone_in: str | None = ON_SCREEN
            if not calibrating and tracker is not None:
                zone_in, blinking = tracker.step(gaze, now)

            # ---- decision engine -------------------------------------------
            if exam_started and not engine.cancelled:
                events = engine.update(
                    now,
                    zone_in,
                    phone_seen=bool(phone_boxes),
                    people_count=len(person_boxes),
                    gaze_enabled=not calibrating,
                )
                for ev in events:
                    total_warnings_issued += 1
                    evidence = save_evidence(raw_frame, frame, EVIDENCE_DIR, f"w{ev.warning_number}_{ev.kind}")
                    play_warning_beep()
                    stamp = time.strftime("%H:%M:%S")
                    if ev.cancelled:
                        log_state("TEST_CANCELLED", engine.cancel_reason, engine.zone, evidence)
                        print(f"[{stamp}] TEST_CANCELLED (Risk {engine.live_risk}): {engine.cancel_reason}")
                    else:
                        log_state(f"WARNING_{ev.warning_number}", ev.reason, engine.zone, evidence)
                        print(f"[{stamp}] WARNING {ev.warning_number}/{engine.cfg.max_warnings} "
                              f"(Risk {engine.live_risk}): {ev.reason}")
            session_peak = max(session_peak, engine.peak_risk)

            # ===============================================================
            # Phase A: fullscreen gaze-verified calibration
            # ===============================================================
            if calibrating:
                if not cal_window_open:
                    open_calibration_window()
                    cal_window_open = True

                target_name, tx, ty = CALIB_POINTS[calib_idx]
                locked_on_dot = False
                gaze_msg = "Look directly at the red dot"

                if gaze is not None:
                    if gaze.ear >= EAR_THRESHOLD and is_gaze_on_calib_target(
                        target_name, gaze.h, gaze.v, calib_center_ref
                    ):
                        calib_hold_buffer.append((gaze.h, gaze.v))
                        if len(calib_hold_buffer) >= 5:
                            arr = np.array(calib_hold_buffer)
                            if (
                                np.std(arr[:, 0]) <= CALIB_STEADY_STD_MAX
                                and np.std(arr[:, 1]) <= CALIB_STEADY_STD_MAX
                            ):
                                locked_on_dot = True
                                gaze_msg = "Hold steady on the dot..."
                                calib_samples[target_name].append((gaze.h, gaze.v))
                            else:
                                calib_hold_buffer.clear()
                                calib_samples[target_name].clear()
                    else:
                        calib_hold_buffer.clear()
                        calib_samples[target_name].clear()
                        gaze_msg = f"Eyes not on {target_name} dot - look at the red dot"
                else:
                    calib_hold_buffer.clear()
                    calib_samples[target_name].clear()      # v1 left stale samples here
                    gaze_msg = "Face not detected - center yourself"

                if len(calib_hold_buffer) >= CALIB_HOLD_FRAMES and locked_on_dot:
                    if target_name == "CENTER" and calib_samples["CENTER"]:
                        med = np.median(calib_samples["CENTER"], axis=0)
                        calib_center_ref = (float(med[0]), float(med[1]))
                    calib_idx += 1
                    calib_hold_buffer.clear()

                    if calib_idx >= len(CALIB_POINTS):
                        candidate = compute_calibrated_bounds(calib_samples)
                        ok, why = validate_bounds(candidate)
                        if ok:
                            first = not exam_started
                            gaze_bounds = candidate
                            calibrating = False
                            exam_started = True
                            tracker = GazeTracker(gaze_bounds)
                            logger.log("CALIBRATION_COMPLETE", bounds=gaze_bounds, initial=first)
                            print(f"Calibration complete. Bounds: {gaze_bounds}")
                            close_calibration_window()
                            cal_window_open = False
                            continue
                        calib_notice = f"Calibration rejected: {why}. Starting over."
                        calib_notice_until = now + 5.0
                        logger.log("CALIBRATION_REJECTED", why)
                        print(calib_notice)
                        reset_calibration_state()
                        target_name, tx, ty = CALIB_POINTS[0]

                progress = len(calib_hold_buffer) / CALIB_HOLD_FRAMES
                canvas = draw_calibration_canvas(
                    frame,
                    screen_w,
                    screen_h,
                    (tx, ty),
                    progress,
                    f"CALIBRATING ({calib_idx + 1}/{len(CALIB_POINTS)}): {target_name} ({int(progress * 100)}%)",
                    gaze_msg,
                    (60, 220, 90) if locked_on_dot else (0, 180, 255),
                    calib_notice if now < calib_notice_until else "",
                )
                cv2.imshow(CALIB_WINDOW, canvas)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    log_state("QUIT_REQUESTED", "Quit pressed during calibration", engine.zone)
                    break
                continue

            # ===============================================================
            # Phase B: HUD for active proctoring
            # ===============================================================
            if engine.cancelled:
                status_text = f"TEST CANCELLED: {engine.cancel_reason}"
                status_color = (0, 0, 230)
            elif engine.phone_active:
                status_text, status_color = "CELL PHONE DETECTED!", (0, 0, 255)
            elif engine.person_active:
                status_text, status_color = "ANOTHER PERSON IN FRAME!", (0, 140, 255)
            elif blinking:
                status_text, status_color = "BLINKING (IGNORED)", (200, 200, 80)
            elif engine.zone != ON_SCREEN:
                status_text = f"{engine.zone} ({engine.away_elapsed(now):.1f}s)"
                status_color = (0, 165, 255)
            else:
                status_text, status_color = "ON SCREEN", (60, 200, 90)

            if gaze is not None:
                cv2.putText(
                    frame,
                    f"Zone:{engine.zone} | H:{gaze.h:.2f} V:{gaze.v:.2f} | EAR:{gaze.ear:.2f}",
                    (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1,
                )

            live, peak = engine.live_risk, engine.peak_risk
            risk_color = (60, 200, 90) if live < 35 else ((0, 165, 255) if live < 70 else (0, 0, 255))
            keys_hint = "Keys: [c] Recalibrate  [r] Reset All  [q] Quit" if dev_mode else "Keys: [q] Quit  (exam mode)"
            cv2.rectangle(frame, (12, 12), (640, 142), (25, 25, 25), -1)
            cv2.putText(frame, f"Status: {status_text}", (24, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)
            cv2.putText(frame,
                        f"Warnings: {engine.warnings}/{engine.cfg.max_warnings}  |  Risk: {live}/100 (peak {peak})",
                        (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58, risk_color, 2)
            cv2.putText(frame, f"45s Pattern: {engine.max_same_zone} same-zone glances", (24, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 255), 1)
            cv2.putText(frame, keys_hint, (24, 128),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1)

            cv2.imshow(EXAM_WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                log_state("QUIT_REQUESTED", "Quit pressed", engine.zone)
                break
            if key in (ord("r"), ord("c")):
                if not dev_mode:
                    log_state("KEY_BLOCKED", f"Key '{chr(key)}' pressed in exam mode", engine.zone)
                    continue
                if key == ord("r"):
                    resets += 1
                    engine.reset()
                    if tracker is not None:
                        tracker.reset()
                    log_state("SESSION_RESET", "Dev reset: warnings and risk cleared", ON_SCREEN)
                    print("Full state reset + recalibrating...")
                else:
                    recalibrations += 1
                    log_state("RECALIBRATION", "Recalibration started", engine.zone)
                    print("Recalibrating...")
                calibrating = True
                reset_calibration_state()
    finally:
        summary = {
            "session_id": logger.session_id,
            "mode": "dev" if dev_mode else "exam",
            "calibrated_bounds": gaze_bounds,
            "total_warnings_issued": total_warnings_issued,
            "warnings_at_end": engine.warnings,
            "peak_risk_score": max(session_peak, engine.peak_risk),
            "test_cancelled": engine.cancelled,
            "cancel_reason": engine.cancel_reason,
            "resets": resets,
            "recalibrations": recalibrations,
            "event_log": str(logger.path),
        }
        logger.log("SESSION_END", **{k: v for k, v in summary.items() if k in ("test_cancelled", "peak_risk_score")})
        logger.close()
        with open(logger.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        face_landmarker.close()
        object_detector.close()
        cap.release()
        cv2.destroyAllWindows()


# ===========================================================================
# PART 4 - Replay runner
# ===========================================================================
DEFAULT_BOUNDS = {"h_min": 0.30, "h_max": 0.70, "v_min": 0.20, "v_max": 0.80}


def load_bounds(bounds_path: str | None, log_path: str | None) -> tuple[dict[str, float], str]:
    if bounds_path:
        data = json.loads(Path(bounds_path).read_text(encoding="utf-8"))
        data = data.get("calibrated_bounds", data)
        return {k: float(data[k]) for k in ("h_min", "h_max", "v_min", "v_max")}, f"file {bounds_path}"
    if log_path:
        found = None
        for line in Path(log_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("event_type") == "CALIBRATION_COMPLETE" and "bounds" in entry:
                found = entry["bounds"]
        if found is None:
            raise SystemExit(f"No CALIBRATION_COMPLETE event with bounds in {log_path}")
        return {k: float(found[k]) for k in ("h_min", "h_max", "v_min", "v_max")}, f"log {log_path}"
    return dict(DEFAULT_BOUNDS), "DEFAULT (generic, not calibrated)"


def analyze_video(
    video_path: str | Path,
    bounds: dict[str, float],
    face_landmarker,
    object_detector,
    *,
    fps_override: float | None = None,
    flip: bool = True,
    max_warnings: int = 1000,
    timeline_path: str | Path | None = None,
) -> dict:
    """Run one video through the pipeline. Returns strikes, duration and timing stats.

    max_warnings is huge by default so the engine never cancels mid-video and every
    labelled segment gets a chance to be detected.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps < 1 or fps > 240:
        print(f"  warning: could not read FPS from {video_path}; assuming 30 (use --fps to override)")
        fps = 30.0

    engine = StrikeEngine(EngineConfig(max_warnings=max_warnings))
    tracker = GazeTracker(bounds)
    strikes: list[tuple[float, str, str]] = []
    frame_ms: list[float] = []
    last_ts_ms = -1
    idx = 0

    timeline_fh = open(timeline_path, "w", newline="", encoding="utf-8") if timeline_path else None
    writer = csv.writer(timeline_fh) if timeline_fh else None
    if writer:
        writer.writerow(["t_sec", "zone", "blinking", "face", "phone", "people", "live_risk", "warnings"])

    try:
        while True:
            ret, raw = cap.read()
            if not ret:
                break
            t = idx / fps
            started = time.perf_counter()

            frame = cv2.flip(raw, 1) if flip else raw
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = max(int(t * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            face_results = face_landmarker.detect_for_video(mp_image, ts_ms)
            gaze = measure_gaze(face_results, w, h)
            phones, people = detect_objects(object_detector, mp_image, ts_ms, w, h)

            zone_in, blinking = tracker.step(gaze, t)
            for ev in engine.update(t, zone_in, bool(phones), len(people)):
                strikes.append((t, ev.kind, ev.reason))

            frame_ms.append((time.perf_counter() - started) * 1000.0)
            if writer:
                writer.writerow([
                    f"{t:.3f}", engine.zone, int(blinking), int(gaze is not None),
                    len(phones), len(people), engine.live_risk, engine.warnings,
                ])
            idx += 1
    finally:
        cap.release()
        if timeline_fh:
            timeline_fh.close()

    total_ms = sum(frame_ms)
    arr = np.array(frame_ms) if frame_ms else np.array([0.0])
    return {
        "video": str(video_path),
        "fps_in_video": fps,
        "frames": idx,
        "duration_sec": idx / fps,
        "strikes": strikes,
        "throughput_fps": (idx / (total_ms / 1000.0)) if total_ms > 0 else None,
        "frame_ms_p50": float(np.percentile(arr, 50)),
        "frame_ms_p95": float(np.percentile(arr, 95)),
    }


def _fmt(x, pct: bool = False, digits: int = 2, unit: str = "") -> str:
    if x is None:
        return "-"
    return f"{x * 100:.0f}%" if pct else f"{x:.{digits}f}{unit}"


def print_table(rows: list[dict], agg: dict) -> None:
    header = f"{'video':<28} {'dur':>7} {'TP':>3} {'FP':>3} {'FN':>3} {'prec':>6} {'recall':>7} {'FP/h':>7} {'lat(s)':>7} {'fps':>6} {'p95ms':>7}"
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{Path(r['video']).name[:28]:<28} {r['duration_sec']:>6.0f}s {r['tp']:>3} {r['fp']:>3} {r['fn']:>3} "
            f"{_fmt(r['precision'], pct=True):>6} {_fmt(r['recall'], pct=True):>7} "
            f"{_fmt(r['fp_per_hour_normal'], digits=1):>7} {_fmt(r['latency_mean_sec']):>7} "
            f"{_fmt(r['throughput_fps'], digits=1):>6} {_fmt(r['frame_ms_p95'], digits=0):>7}"
        )
    if len(rows) > 1:
        print("-" * len(header))
        print(
            f"{'ALL':<28} {agg['duration_sec']:>6.0f}s {agg['tp']:>3} {agg['fp']:>3} {agg['fn']:>3} "
            f"{_fmt(agg['precision'], pct=True):>6} {_fmt(agg['recall'], pct=True):>7} "
            f"{_fmt(agg['fp_per_hour_normal'], digits=1):>7} {_fmt(agg['latency_mean_sec']):>7}"
        )
    print("\nfps = replay throughput on this machine (not the video's frame rate); lat = strike delay after segment start.")
    for r in rows:
        for fp in r["false_positives"]:
            print(f"  FALSE POSITIVE  {Path(r['video']).name} @ {fp['time']:.1f}s  [{fp['kind']}] {fp['reason']}")
        for m in r["missed"]:
            print(f"  MISSED          {Path(r['video']).name} {m['label']} {m['start']:.1f}-{m['end']:.1f}s")


def run_replay(args: argparse.Namespace) -> int:
    if args.labels and len(args.videos) != 1:
        raise SystemExit("--labels works with exactly one video; use <stem>.labels.json files for several")

    bounds, bounds_src = load_bounds(args.bounds, args.bounds_from_log)
    print(f"Gaze bounds: {bounds}  (from {bounds_src})")
    if bounds_src.startswith("DEFAULT"):
        print("  warning: using generic bounds; gaze results will not reflect your own calibration.")

    face_landmarker, object_detector = create_detectors()
    results: list[dict] = []
    try:
        for video in args.videos:
            vp = Path(video)
            labels_path = Path(args.labels) if args.labels else vp.parent / f"{vp.stem}.labels.json"
            segments = load_segments(labels_path) if labels_path.exists() else []
            if not labels_path.exists():
                print(f"  note: no labels for {vp.name}; treating the whole video as normal behaviour")

            timeline = None
            if args.timeline:
                tl = Path(args.timeline)
                timeline = tl / f"{vp.stem}.timeline.csv" if tl.is_dir() else tl

            print(f"Replaying {vp.name} ...")
            run = analyze_video(
                vp, bounds, face_landmarker, object_detector,
                fps_override=args.fps, flip=not args.no_flip, timeline_path=timeline,
            )
            scored = score_strikes(run["strikes"], segments, run["duration_sec"], args.tolerance)
            scored.update(
                video=run["video"],
                throughput_fps=run["throughput_fps"],
                frame_ms_p95=run["frame_ms_p95"],
                frame_ms_p50=run["frame_ms_p50"],
                strikes=[{"time": round(t, 2), "kind": k, "reason": r} for t, k, r in run["strikes"]],
            )
            results.append(scored)
    finally:
        face_landmarker.close()
        object_detector.close()

    agg = aggregate_results(results)
    print_table(results, agg)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"bounds": bounds, "bounds_source": bounds_src, "aggregate": agg, "videos": results}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {args.json_out}")
    return 0


# ===========================================================================
# PART 5 - Command line
# ===========================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EyeTrack AI: live exam proctor, or replay/score recorded videos (--replay).",
    )
    ap.add_argument("--dev", action="store_true", help="live mode: enable [r] reset and [c] recalibrate keys")
    ap.add_argument("--replay", dest="videos", nargs="+", metavar="VIDEO",
                    help="replay recorded video(s) instead of using the webcam")
    ap.add_argument("--labels", help="replay: labels JSON (single video only)")
    ap.add_argument("--bounds", help="replay: JSON with h_min/h_max/v_min/v_max (or a *_summary.json)")
    ap.add_argument("--bounds-from-log", help="replay: logs/session_*.jsonl containing CALIBRATION_COMPLETE")
    ap.add_argument("--tolerance", type=float, default=2.0,
                    help="replay: seconds after a segment ends that a strike still counts (default 2)")
    ap.add_argument("--fps", type=float, help="replay: override the video's frame rate")
    ap.add_argument("--no-flip", action="store_true", help="replay: video is already mirrored; do not flip")
    ap.add_argument("--timeline", help="replay: write per-frame CSV (file, or a directory for several videos)")
    ap.add_argument("--json", dest="json_out", help="replay: write full report as JSON")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.videos:
        return run_replay(args)
    run_live(args.dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
