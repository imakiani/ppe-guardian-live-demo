# PPE Guardian: real-time kitchen safety monitoring with computer vision

PPE Guardian turns the CCTV cameras a kitchen already has into a live food-safety inspector. It checks every worker for **gloves, hairnets and masks**, flags violations with photo evidence, and keeps a record managers can act on.

This repository is a **live demo** that runs the PPE model on real, public kitchen cameras: Dodo Pizza publishes live views of its kitchens on Ivideon, and the demo analyses eight of them.

**Demo video (72 s):** [docs/demo.mp4](docs/demo.mp4)

![Live dashboard](docs/dashboard.png)

## Problem

In commercial kitchens, a missing glove, hairnet or mask is a food-safety risk, and it is usually caught only in occasional manual inspections. Managers cannot watch every camera all day, so violations go unnoticed, nothing records when or where they happened, and compliance cannot be measured or improved.

## Solution

A computer-vision model looks at each camera frame and detects six classes: `glove`, `hairnet`, `mask` and their absence `no_glove`, `no_hairnet`, `no_mask`. When a violation is visible, the dashboard marks that kitchen in red and saves an **evidence snapshot** to the incident log (at most one per kitchen per minute, so a single episode doesn't flood the log).

The full product (not in this demo repository) adds zones and rules per camera, WhatsApp alerts to supervisors, compliance trends, optional staff recognition, and a GPU video pipeline (NVIDIA DeepStream + TensorRT) that analyses every frame of every camera in real time.

## Key features (demo)

- Live analysis of 8 real kitchen cameras, one frame per kitchen every few seconds
- Detections drawn on each frame: green for PPE worn, red for PPE missing
- Kitchen tiles outlined in red while a violation is in view
- Incident log with evidence snapshots (click to enlarge)
- Live counters: kitchens online, violations in view, PPE items detected, incidents logged
- **Recorded clips:** 30 s of real kitchen video from the public streams, with the PPE model run on every frame (boxes held briefly so they don't flicker, and a PPE VIOLATION banner when a missing item persists for about a second). Record and annotate new clips with `annotate_clip.py`.

![Recorded clip: Tyumen kitchen](docs/clip_tyumen.jpg)

## How it works

```
Ivideon public kitchen cameras ──► worker.py ──► PPE model (YOLO) ──► web/live/*.jpg + status.json + incidents
                                                                              │
                                                     web/index.html (dashboard, polls every 4 s)
```

## Run it

Requirements: Python 3.9+, an NVIDIA GPU is recommended (CPU works, slower).

```bash
pip install -r requirements.txt
# put the trained PPE model at models/ppe_model.pt (weights are not included in this repo)
python worker.py          # starts analysing the kitchens
python serve.py           # dashboard at http://127.0.0.1:8770/
```

Settings (environment variables): `MODEL_PATH`, `CONF` (detection threshold, default 0.35), `INTERVAL` (seconds between rounds, default 4). Kitchens are listed in `cameras.json`.

## Technologies

- **Model:** YOLO (Ultralytics YOLO26) trained on labelled kitchen images for the six PPE classes
- **Worker:** Python, OpenCV, Pillow
- **Dashboard:** plain HTML, CSS and JavaScript (no build step)
- **Full product:** NVIDIA DeepStream, TensorRT, FastAPI, PostgreSQL, Docker, WebSockets, InsightFace

## Target users

Restaurant chains, pizza and fast-food kitchens, food factories and their food-safety and quality teams.

## Notes

- **Footage:** live public cameras published by Dodo Pizza on Ivideon. This demo only reads the public live preview, stores evidence snapshots locally, and does **no face recognition**.
- **Accuracy:** wide ceiling cameras make gloves and hairnets small, so some items are missed. The production system analyses every frame and uses per-camera zones to improve accuracy.
- **Model weights** are not included in this repository.

## Author

Ahsan Hameed Kayani, MS Artificial Intelligence, Bahria University Islamabad
