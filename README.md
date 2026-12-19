![AI Vision QA Dashboard](docs/social-preview.png)

# AI Vision QA Dashboard

## Overview

AI Vision QA Dashboard is a Python application that turns uploaded images into visual quality decisions. It combines classical OpenCV surface-defect detection with Ultralytics YOLOv8 object detection, persists inspection history in SQLite, and presents results through a Streamlit dashboard.

## Business Problem

Manual visual inspection is slow, repetitive, and inconsistent. This project provides a reproducible inspection workflow that:

- Detects high-contrast surface defects or general COCO objects.
- Produces a clear pass, defect, or object-found verdict.
- Records inspection evidence and category counts for trend analysis.
- Makes the full workflow usable through an interactive dashboard and CLI.

## Architecture / Workflow

![Architecture and workflow](docs/architecture.png)

The main flow is **Image Input -> YOLOv8 Detection -> Anomaly / QA Scoring -> SQLite Logging -> Streamlit Dashboard**. The dashboard also exposes the classical OpenCV defect pipeline as an alternative detection method.

## Key Features

- **OpenCV surface inspection:** grayscale conversion, Gaussian blur, background subtraction, thresholding, morphology, contour filtering, and scratch/spot classification.
- **YOLOv8 object detection:** pretrained `yolov8n.pt` inference with adjustable confidence and per-class counts.
- **Interactive dashboard:** upload images, inspect batches, review SQLite statistics, and view held-out evaluation metrics.
- **Persistent quality history:** timestamp, filename, method, verdict, detection count, and category counts stored in SQLite.
- **Reproducible evaluation:** deterministic synthetic dataset, stratified 70/30 split, tune-only parameter selection, and held-out test metrics.
- **CLI workflow:** JSON inspection output for one image or a folder.

On the repository's generated held-out test set, the OpenCV pipeline achieved **0.983 accuracy**, **1.000 precision**, **0.967 recall**, and **0.983 F1**. These are synthetic-data results, not evidence of factory performance.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Surface detection | OpenCV, NumPy |
| General object detection | Ultralytics YOLOv8n |
| Dashboard | Streamlit |
| Data and analytics | Pandas, SQLite |
| Evaluation and visuals | Matplotlib, Pillow |
| Testing | pytest |

## How to Run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Generate deterministic synthetic images and demo scenes
python scripts/generate_samples.py

# Launch the dashboard
streamlit run app/dashboard.py
```

Optional validation and CLI commands:

```powershell
python scripts/run_evaluation.py
pytest -q
python scripts/detect_cli.py data/samples --method yolo
python scripts/detect_cli.py data/samples --method opencv
```

The first YOLO inference downloads `yolov8n.pt`; the model weights are excluded from Git.

## License

MIT. See [LICENSE](LICENSE). Ultralytics model weights have separate distribution terms.
