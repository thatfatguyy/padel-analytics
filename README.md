# Padel Game Analytics — Shot Classification System

> A computer vision pipeline that processes padel match footage from overhead security cameras, detects and tracks players and ball, classifies shot types in real time, and exports structured analytics to JSON and CSV.



## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Demo Output](#demo-output)
3. [Project Structure](#project-structure)
4. [Environment Setup](#environment-setup)
5. [Installation](#installation)
6. [Running the Pipeline](#running-the-pipeline)
7. [Configuration Guide](#configuration-guide)
8. [Output Files](#output-files)
9. [Tech Stack](#tech-stack)
10. [Future Roadmap](#future-roadmap)

---

## Project Overview

This project builds a full **computer vision analytics pipeline** specifically designed for padel match videos captured from overhead/diagonal security cameras. Given the real-world constraints of such footage — tiny ball size (~5px), no custom-trained detection model, 25fps fixed-angle camera, white ball against a blue court — the system uses a multi-stage hybrid approach combining classical computer vision (frame differencing, Kalman filtering, background subtraction) with deep learning (YOLOv8 + ByteTrack for player tracking).

### What it detects and outputs

| Output | Description |
|--------|-------------|
| Player tracking | Persistent IDs and roles (Player 1–4) via YOLOv8 + ByteTrack |
| Ball tracking | Frame-differencing + Kalman filter, works on 5px ball |
| Shot events | Type, timestamp, frame, player, confidence, position, velocity |
| Analytics report | Per-player stats, rally analysis, shot distribution |
| Annotated video | Bounding boxes, trajectory trails, shot labels, HUD overlay |
| CSV export | One row per shot event |
| JSON export | Structured shot events + full analytics report |

---

## Demo Output

```
==========================================================
  FINAL RESULTS
==========================================================
  Total shots:    157
  forehand  :  52  ████████████████████████████████████████████████████
  backhand  :  41  █████████████████████████████████████████
  drive     :  28  ████████████████████████████
  volley    :  19  ███████████████████
  lob       :  11  ███████████
  smash     :   6  ██████

  Output: outputs/videos/match_annotated.mp4
==========================================================
```

---


## Project Structure

```
padel_analytics/
│
├── configs/
│   └── config.yaml              # All parameters — start here for tuning
│
├── datasets/
│   ├── raw_videos/              # Put your input .mp4 files here
│   └── sample/                  # Short clips for quick testing
│
├── models/
│   └── yolov8n.pt               # Auto-downloaded on first run
│
├── detection/
│   └── ball_detector.py         # MotionBallDetector, CourtMaskBuilder,
│                                #   StaticMaskBuilder
│
├── tracking/
│   └── tracker.py               # PadelTracker (YOLO players + motion ball)
│
├── classification/
│   └── shot_classifier.py       # 7-gate rule-based classifier
│
├── analytics/
│   ├── analytics_engine.py      # Stats aggregation, rally detection
│   └── exporter.py              # CSV and JSON export
│
├── visualization/
│   └── annotator.py             # Bounding boxes, labels, HUD overlay
│
├── dashboard/
│   ├── app.py                   # Streamlit dashboard
│   └── charts.py                # Matplotlib chart generators
│
├── utils/
│   ├── video_utils.py
│   └── logger.py
│
├── outputs/
│   ├── videos/                  # Annotated output MP4s
│   ├── json/                    # JSON exports
│   └── csv/                     # CSV exports
│
├── diagnose.py                  # Run this first to check your video
├── main.py                      # Pipeline entry point
├── requirements.txt
└── README.md
```

---

## Environment Setup

### Requirements

- **Python:** 3.10 or 3.11 (3.12 has compatibility issues with some CV packages)
- **OS:** Windows 10/11, Ubuntu 20.04+, macOS 12+
- **RAM:** Minimum 8GB (16GB recommended for 1080p video)
- **GPU:** Optional but recommended. NVIDIA GPU with CUDA 11.8+ gives ~4× speedup
- **Disk:** ~2GB for model weights + output videos

### `requirements.txt`

```
opencv-python==4.9.0.80
numpy==1.26.4
pandas==2.2.1
matplotlib==3.8.3
PyYAML==6.0.1
tqdm==4.66.2
ultralytics==8.1.47
torch==2.2.1
torchvision==0.17.1
scipy==1.12.0
Pillow==10.2.0
streamlit==1.32.2
plotly==5.20.0
```

---

## Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/padel-analytics.git
cd padel-analytics
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv padel_env
padel_env\Scripts\activate

# macOS / Linux
python3 -m venv padel_env
source padel_env/bin/activate
```

### Step 3 — Install PyTorch

**CPU only (safe default, works everywhere):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GPU (CUDA 11.8) — significantly faster:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Verify GPU is available:**
```bash
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

### Step 4 — Install all other dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Verify installation

```bash
python -c "import ultralytics; ultralytics.checks()"
```

You should see `YOLOv8 checks passed ✓`. The YOLOv8 weights (`yolov8n.pt`) are downloaded automatically on first run.

### Step 6 — Create output directories

```bash
mkdir -p outputs/videos outputs/json outputs/csv datasets/raw_videos
```

---

## Running the Pipeline

### Basic usage

```bash
python main.py --video datasets/raw_videos/match.mp4
```

### No preview window (faster, for servers or long videos)

```bash
python main.py --video datasets/raw_videos/match.mp4 --no-display
```

### Custom output name

```bash
python main.py --video datasets/raw_videos/match.mp4 --output-name match_01
```

### Custom config file

```bash
python main.py --video datasets/raw_videos/match.mp4 --config configs/my_config.yaml
```

### Run diagnostics first (recommended for new videos)

```bash
python diagnose.py --video datasets/raw_videos/match.mp4
```

This tests each pipeline stage independently and tells you which parameters to adjust before running the full pipeline.

### Launch the analytics dashboard

After processing at least one video:

```bash
streamlit run dashboard/app.py
```

Then upload the JSON report file from `outputs/json/` in the sidebar.

---

## Configuration Guide

All parameters are in `configs/config.yaml`. The most important ones:

```yaml
ball_detector:
  diff_threshold: 20    # Motion sensitivity
                        # INCREASE (25–35) if too many false ball detections
                        # DECREASE (12–18) if ball is frequently missed

shot_classifier:
  cooldown_seconds: 1.0         # Min gap between shots — don't lower below 0.8
  min_shot_speed_px: 12         # LOWER to 6 if real shots are being missed
  max_player_ball_dist_px: 220  # RAISE to 350 if shots blocked (wide camera)
  velocity_change_threshold: 2.0 # LOWER to 1.0 if missing shots
```

**Quick tuning guide:**

| Symptom | Fix |
|---------|-----|
| Too many phantom shots | Raise `diff_threshold` to 28–35 |
| Real shots not detected | Lower `min_shot_speed_px` to 6–8 |
| Shot count keeps climbing without hits | Raise `cooldown_seconds` to 1.5 |
| Ball frequently lost mid-rally | Lower `diff_threshold` to 15–18 |
| "No player nearby" blocking shots | Raise `max_player_ball_dist_px` to 350 |

---

## Output Files

After running `main.py`, three output files are created:

### `outputs/videos/{name}_annotated.mp4`

The original video with overlays:
- Coloured bounding boxes per player with persistent track ID
- Ball position as a glowing dot
- Ball trajectory trail (last 25 positions)
- Shot label that floats upward and fades out over 1.5 seconds
- Top-left HUD showing running shot counts per type

### `outputs/csv/{name}_shots.csv`

One row per detected shot:

| Column | Description |
|--------|-------------|
| `frame` | Frame number in source video |
| `timestamp_sec` | Time in seconds from video start |
| `shot_type` | forehand / backhand / smash / volley / lob / drive |
| `player_id` | Player_1 / Player_2 / Player_3 / Player_4 |
| `confidence` | Classification confidence 0.0–1.0 |
| `ball_x`, `ball_y` | Ball pixel coordinates at moment of shot |
| `player_x`, `player_y` | Player centre pixel coordinates |
| `ball_vx`, `ball_vy` | Ball velocity in pixels/frame |

```
---

```
## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Object detection | YOLOv8 nano (Ultralytics) | Fast, accurate person detection; no custom training needed |
| Player tracking | ByteTrack | No ReID model required; robust to brief occlusions; CPU-friendly |
| Ball detection | OpenCV frame differencing + MOG2 | Only viable approach for 5px ball; no training data needed |
| Ball tracking | OpenCV Kalman Filter | Fills detection gaps; provides velocity for shot classification |
| Shot classification | Rule-based (7 gates) | No labelled data required; explainable; tunable |
| Analytics | Pandas + NumPy | Fast tabular processing |
| Visualisation | OpenCV + Matplotlib | Real-time annotation + offline charts |
| Dashboard | Streamlit + Plotly | Browser-based interactive analytics |
| Configuration | PyYAML | Human-readable, version-controllable config |

---

## Future Roadmap

- [ ] Fine-tuned YOLOv8 ball detector (Roboflow dataset)
- [ ] LSTM shot classifier (requires ~200 labelled shots per class)
- [ ] Court homography for normalised position analytics
- [ ] Bounce detection via Kalman vertical deceleration
- [ ] REST API (FastAPI) for web integration
- [ ] Docker container for one-command deployment

---


## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the detection and tracking backbone
- [OpenCV](https://opencv.org/) for the computer vision primitives

---

