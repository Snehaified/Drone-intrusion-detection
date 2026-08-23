# Unauthorized Drone Intrusion Detection & Risk Assessment

An end-to-end computer vision pipeline that detects unauthorized drones near restricted airspace, tracks them across frames, predicts their trajectory, and raises a risk alert before they enter a restricted zone.

```
Video Feed → YOLO Detection → ByteTrack → Kalman Trajectory → Zone Risk Assessment → Dashboard
```

---

## The Problem

Counter-drone systems fail most often not because they miss drones — but because they confuse drones with **birds**. Small, fast-moving objects at distance look nearly identical. This causes constant false alarms, which erodes trust in the system (see: [2018 Gatwick Airport incident](https://en.wikipedia.org/wiki/Gatwick_Airport_drone_incident)).

This project explicitly targets that **3-class discrimination problem** (drone / bird / aircraft) rather than treating detection as solved, and builds a full intrusion risk pipeline on top of it.

---

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| 1. Detection | `src/detect.py` | Fine-tuned YOLOv8s at 960px resolution for small object accuracy |
| 2. Tracking | `src/track.py` | ByteTrack assigns persistent IDs across frames |
| 3. Trajectory | `src/trajectory.py` | Constant-velocity Kalman filter predicts future position |
| 4. Risk Analysis | `src/risk.py` | Rule-based zone scoring — GREEN / YELLOW / RED |
| 5. Pipeline | `src/pipeline.py` | Orchestrates all stages, outputs annotated video + risk log |
| 6. Dashboard | `src/dashboard.py` | Streamlit UI for reviewing events and annotated footage |

---

## Results

<img width="2924" height="1504" alt="image" src="https://github.com/user-attachments/assets/1f5b3a26-04cb-4d52-9a2a-a29228a3a571" />


Trained on the [Roboflow drone-bird dataset](https://universe.roboflow.com/harish-njric/drone-yolo-2) — 7,800+ images, YOLOv8s, A100 GPU, 82 epochs.

| Metric | All | Drone | Bird |
|---|---|---|---|
| Precision | 0.934 | 0.911 | 0.956 |
| Recall | 0.896 | 0.883 | 0.908 |
| mAP@50 | 0.923 | 0.903 | 0.943 |
| mAP@50-95 | 0.481 | 0.417 | 0.544 |

Tracking evaluated on [Anti-UAV410](https://github.com/HwangBo94/Anti-UAV410) thermal IR sequences:

| Metric | Value |
|---|---|
| Unique tracks | 22 |
| Avg track length | 16.2 frames |
| Max track length | 70 frames |
| High-risk events logged | 212 |

---

## Repo Structure

```
drone-intrusion-detection/
├── src/
│   ├── detect.py          # YOLO training, evaluation, inference
│   ├── track.py           # ByteTrack integration + track history
│   ├── trajectory.py      # Kalman filter trajectory prediction
│   ├── risk.py            # Zone-based risk scoring
│   ├── pipeline.py        # End-to-end orchestration
│   └── dashboard.py       # Streamlit dashboard
├── data/                  # gitignored — see data/README.md
├── models/                # gitignored — trained weights
├── outputs/               # annotated videos, risk logs
├── configs/               # zone definitions, hyperparameters
├── train_drone.sh         # Slurm job script for GPU cluster training
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/Snehaified/Drone-intrusion-detection.git
cd Drone-intrusion-detection
pip install -r requirements.txt
```

Download the dataset (see `data/README.md` for full instructions):

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_KEY")
project = rf.workspace("harish-njric").project("drone-yolo-2")
project.version(1).download("yolov8", location="data/roboflow_drone_bird")
```

---

## Usage

**Train** (on GPU cluster via Slurm):
```bash
sbatch train_drone.sh
```

**Or train locally:**
```bash
python src/detect.py train --data data/roboflow_drone_bird/data.yaml
```

**Run the full pipeline on a video:**
```bash
python src/pipeline.py --weights models/best.pt --source data/test_drone.mp4
```

**Launch the dashboard:**
```bash
cd src && streamlit run dashboard.py
```

---

## Datasets

| Dataset | Purpose | Access |
|---|---|---|
| [Roboflow drone-yolo-2](https://universe.roboflow.com/harish-njric/drone-yolo-2) | Detection training | Free, instant |
| [Anti-UAV410](https://github.com/HwangBo94/Anti-UAV410) | Tracking benchmark (thermal IR) | Google Drive (code: a410) |

---

## Design Decisions

- **960px input resolution** instead of YOLO default 640px — drones are often under 32px; higher resolution directly improves small object recall
- **Rule-based risk scoring** instead of a learned classifier — in safety-critical contexts an auditable "why was this flagged red" answer matters more than marginal accuracy gains from a black box
- **Kalman filter baseline** for trajectory — constant-velocity breaks on hover/acceleration, which is acknowledged and quantified rather than hidden

---

## Requirements

```
ultralytics>=8.3.0
supervision>=0.24.0
opencv-python>=4.10.0
filterpy>=1.4.5
shapely>=2.0.0
streamlit>=1.38.0
pandas>=2.2.0
numpy>=1.26.0
```
