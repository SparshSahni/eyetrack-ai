# EyeTrack AI — Webcam Exam Proctoring Prototype

A real-time exam proctoring prototype that runs **entirely on a laptop CPU**, with no cloud services or paid APIs.
It tracks the examinee's gaze, detects phones and extra people, scores suspicious behaviour over time, and saves an audit log and evidence frames **for a human reviewer**.

It also includes a **replay mode** that runs recorded videos through the same pipeline and scores the result against labelled timestamps, so false alarms and misses can be measured instead of guessed.

> **Status:** prototype / portfolio project. It flags behaviour that *may* indicate cheating. It is not a replacement for human proctors and is not tamper-proof (see [Limitations](#limitations)).

---

## Features

- **5-point gaze calibration.** Fullscreen dots at the centre and four corners. The user must hold a steady gaze on each one, and calibrations where the eyes barely moved are rejected.
- **Iris-based gaze tracking** using MediaPipe FaceLandmarker (478 landmarks), classified into `ON_SCREEN`, `OFF_LEFT`, `OFF_RIGHT`, `OFF_UP`, `OFF_DOWN` or `NO_FACE`.
- **Blink handling.** Blinks shorter than 0.4 s are ignored and the previous zone is held, while longer eye closures are still classified, so looking down with drooping lids cannot hide.
- **Phone and extra-person detection** using EfficientDet-Lite0, with score and size filters and time-based persistence.
- **Rule-based decision engine** with debouncing, **one strike per violation episode**, a 3 s cooldown, and a 3-warning escalation.
- **Rolling 45 s risk score (0–100)** combining off-screen time, repeated glances to the same side (peek-and-return) and sustained look-away. Live and peak risk are tracked separately.
- **Audit trail.** Append-only `JSONL` event log (flushed to disk per event), raw and annotated evidence frames at every warning, and a session summary.
- **Exam mode vs dev mode.** In exam mode only `q` works. The recalibrate and reset keys are blocked and any attempt is logged.
- **Replay and evaluation.** Precision, recall, false alarms per hour of normal footage, detection delay and throughput.
- **31 unit tests** that replay synthetic timelines through the decision logic.

## How it works

```
Webcam -> mirror, RGB, timestamp
   |-> FaceLandmarker -> iris ratios + eye aspect ratio -> GazeTracker (blink hold, median smoothing, zone)
   '-> EfficientDet-Lite0 -> phone / person filters
                                   \                 /
                                    -> StrikeEngine (debounce, episodes, cooldown, risk) -> warnings
                                                            |
                          beep + logs/*.jsonl + evidence/ images + on-screen HUD + summary JSON
```

1. **Calibration.** For each of five fullscreen dots the user looks at it until the gaze is steady for 20 frames. The median gaze at each corner defines a personal "on-screen box" (plus a small margin).
2. **Gaze ratios.** Horizontal ratio is where the iris sits between the eye corners, and vertical ratio is where it sits between the eyelids. Both eyes are averaged, then median-smoothed over 5 frames.
3. **Zones.** The smoothed gaze is compared with the calibrated box.
4. **Decision engine.** A pure-logic `StrikeEngine` (no OpenCV inside) turns `(time, zone, phone seen, people count)` into warnings. Priority is phone, then extra person, then look-away, then high risk. The third warning cancels the test.
5. **Output.** Each warning beeps, writes a log line and saves evidence for review.

### Risk score

```
risk = min(100,  80 x (off-screen seconds in last 45 s / 45)
               + 10 x (glances to the most-repeated zone - 1)
               + min(20, 5 x seconds of current look-away)
               + 50 if phone active  + 50 if extra person active)
```

The weights are hand-chosen heuristics. Replay mode is how they should be tuned.

## Tech stack

| Technology | Used for |
|---|---|
| Python 3.10+ | Application |
| OpenCV | Webcam capture, drawing the HUD and calibration screen, saving evidence, reading videos |
| NumPy | Distances, medians, standard deviation |
| MediaPipe FaceLandmarker | Face, eyelid and iris landmarks (pretrained) |
| MediaPipe ObjectDetector (EfficientDet-Lite0) | Phone and person detection (pretrained) |
| `unittest` | Tests for the engine, scoring, gaze tracker and replay |

The neural networks are **pretrained and used for inference only**. The calibration, signal processing, decision logic, logging and evaluation are the original work in this project.

## Installation

Requires Python 3.10 or newer and a webcam.

```bash
git clone https://github.com/SparshSahni/eyetrack-ai.git
cd eyetrack-ai
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The two model files (`face_landmarker.task`, `efficientdet_lite0.tflite`) are downloaded automatically on first run, so an internet connection is needed once.

On macOS, allow camera access for your terminal when prompted (System Settings -> Privacy & Security -> Camera).

## Usage

### Live proctoring

```bash
python eyetrack_proctor.py          # exam mode: only [q] works
python eyetrack_proctor.py --dev    # also [c] recalibrate and [r] full reset
```

1. Complete the fullscreen 5-dot calibration.
2. The proctoring window then opens, showing status, warnings (x/3) and live and peak risk.
3. Press `q` to quit.

Output:

- `logs/session_<time>.jsonl` — one JSON event per line (`WARNING_n`, `TEST_CANCELLED`, `CALIBRATION_COMPLETE`, `KEY_BLOCKED`, `CAMERA_LOST`, ...)
- `logs/session_<time>_summary.json` — end-of-session summary
- `evidence/` — raw and annotated frames saved at every warning

### Replay and evaluation

Record clips with any camera app: several minutes of normal behaviour, plus scripted violations with timestamps. Describe the violations in a labels file next to the video (`clip.labels.json`; see [`example.labels.json`](example.labels.json)):

```json
{
  "segments": [
    {"start": 20.0, "end": 24.0, "label": "look_away"},
    {"start": 60.0, "end": 66.0, "label": "phone"},
    {"start": 80.0, "end": 86.0, "label": "person"}
  ]
}
```

Then run:

```bash
python eyetrack_proctor.py --replay clip.mov --bounds-from-log logs/session_<time>.jsonl
```

Useful options:

| Option | Purpose |
|---|---|
| `--bounds-from-log FILE` / `--bounds FILE` | Gaze bounds from a live calibration of the same person, camera and seat |
| `--labels FILE` | Labels file for a single video (default: `<video-stem>.labels.json`) |
| `--timeline out.csv` | Per-frame CSV of zone, risk and detections |
| `--json report.json` | Full report as JSON |
| `--tolerance S` | Seconds after a segment ends that a warning still counts (default 2) |
| `--no-flip` | Video is already mirrored |
| `--fps N` | Override the video frame rate |

Anything outside a labelled segment is treated as normal behaviour, so any warning there counts as a **false positive**. A labelled segment with no warning is a **miss**.

### Evaluation method

Replay prints one row per video and a combined total:

| Metric | Meaning |
|---|---|
| TP / FP / FN | Warnings that matched a labelled violation / warnings outside any labelled segment / labelled violations with no warning |
| Precision | Share of warnings that were real violations |
| Recall | Share of labelled violations that produced a warning |
| FP per hour | False alarms per hour of footage that contains no labelled violation |
| Latency | Seconds from the start of a violation to the warning |
| FPS / p95 ms | Replay throughput and 95th-percentile per-frame processing time on the machine used |

A warning matches the first unmatched compatible labelled segment whose time range (plus the tolerance) contains it. Extra warnings inside an already-matched segment are reported separately and are not counted as false positives.

**Scope of the evaluation:** the unit tests verify the decision logic. Detection accuracy depends on the person, camera, lighting and seat, and it has not been validated across many users or conditions. Treat it as a prototype and run the replay on your own setup before relying on any result.

## Configuration

Thresholds are constants near the top of `eyetrack_proctor.py` (calibration, blink, detection filters) and in `EngineConfig` (persistence, grace, cooldown, window, max warnings).

| Parameter | Default | Role |
|---|---|---|
| `EAR_THRESHOLD` / `BLINK_MAX_DURATION` | 0.20 / 0.40 s | Eye-closed threshold; longest closure ignored as a blink |
| `PHONE_SCORE_THRESHOLD` / `PHONE_MAX_AREA_RATIO` | 0.38 / 0.45 | Phone confidence; ignore boxes larger than this share of the frame |
| `PERSON_SCORE_THRESHOLD` | 0.45 | Person confidence |
| `look_away_grace_sec` | 1.5 s | Continuous off-screen time before a strike |
| `warning_cooldown_sec` | 3.0 s | Minimum gap between strikes |
| `temporal_window_sec` | 45 s | Window for the risk score |
| `max_warnings` | 3 | Warnings before the test is cancelled |

## Project structure

```
eyetrack_proctor.py     # everything: decision engine, scoring, live proctor, replay, CLI
example.labels.json     # example labels file for replay
requirements.txt
tests/                  # 31 unit tests
logs/ evidence/         # created at runtime (git-ignored)
```

Inside `eyetrack_proctor.py`: the decision logic (`StrikeEngine`, `Debounced`) and the scoring (`score_strikes`) are pure Python with no OpenCV or MediaPipe calls, so they can be tested without a camera.

## Testing

```bash
python -m unittest discover -s tests -v
```

The tests cover the engine (one strike per episode, persistence, blink continuity, boundary flicker, cooldown, escalation, risk re-arming), the scoring rules, the gaze tracker, and the replay pipeline using a synthetic video and stand-in detectors. The camera, calibration UI and live window are verified manually.

## Limitations

- **Webcam gaze is coarse.** Vertical gaze is the weakest signal, and there is no head-pose compensation, so head movement can distort results.
- **Looking away is not proof of cheating.** Thinking, scratch paper, eye strain and disabilities can all trigger it. A real deployment should flag for human review instead of auto-cancelling.
- **Not tamper-proof.** Whoever controls the machine can stop the process, edit local logs or use a virtual camera. Real integrity needs server-side logging or a lockdown environment.
- **Detection gaps.** A phone below the camera view, very close to the lens, or a second device can be missed. There is no liveness check, so a photo could fool the face tracker.
- **Thresholds were tuned by testing** on limited setups, not validated across many people, glasses, skin tones, cameras and lighting conditions.
- **Privacy.** The system saves face images as evidence. Any real use needs informed consent, minimal retention and secure storage.

## Future work

- Head pose from the facial transformation matrix, combined with gaze
- Per-user eye-openness baseline and calibration drift detection
- Flag-for-review workflow and a reviewer dashboard instead of auto-cancel
- Run object detection every few frames for speed
- Larger multi-person evaluation and threshold sweeps using replay
- Browser version with server-side signed event logs

## Acknowledgements

Built with [MediaPipe](https://developers.google.com/mediapipe), [OpenCV](https://opencv.org/) and [NumPy](https://numpy.org/). The face and object detection models are pretrained models provided by Google MediaPipe.
