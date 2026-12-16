# ai-vision-qa-dashboard

A small image-inspection project with a classical OpenCV pipeline for surface defects, an Ultralytics YOLO wrapper for general objects, a Streamlit dashboard, and a pytest suite.

## What it does

- Finds high-contrast regions on metal-like images using background subtraction, thresholding, morphology, and contours.
- Runs pretrained YOLOv8n for general COCO object detection and per-class counts.
- Logs dashboard inspections to a local SQLite database.
- Evaluates the surface detector on a held-out split of generated, labelled images.

## Data

The surface-defect dataset is synthetic: each image is generated from a noise-and-gradient texture with a drawn scratch, spot, or crack-like line, or left clean. A small seeded share of defects is low-contrast. The images and labels demonstrate the method; they do not represent factory performance or real product defects.

Run `python scripts/generate_samples.py` to generate 200 labelled images and four self-generated YOLO demo scenes. Generated inspection images are stored in ignored `data/synthetic/`; small demo scenes are stored in `data/samples/`. See [data/README.md](data/README.md) for image origins and license notes.

## Approach

The OpenCV pipeline converts each image to grayscale, suppresses fine texture with a small Gaussian blur, estimates the local background with a larger Gaussian blur, then thresholds the absolute difference. Morphological open/close operations clean the mask; contours smaller than the selected area are discarded. Remaining regions are marked as `scratch` when their bounding box is elongated and `spot` otherwise. These labels are simple shape guesses, not trained defect classes.

![A generated metal-like image and the OpenCV detections on the same image](reports/figures/synthetic_before_after.png)

Threshold and minimum area are selected on a deterministic tune split. The reported metrics use only the separate held-out test split.

## YOLO and its limits

YOLO uses Ultralytics' pretrained `yolov8n.pt`, downloaded when first needed, to find general COCO objects and count detections by class. The model is not trained to detect scratches, dents, or other custom surface defects. In the actual CLI run on the four included self-generated scenes, it reported one `stop sign` on the apple illustration and no detections on the other three. These simplified drawings are only a wrapper/inference demonstration, not an accuracy benchmark. Training on a labelled defect dataset such as NEU-DET is the natural next step; the annotation format and training workflow would need to be adapted to that dataset.

## Dashboard

Run the app locally with `streamlit run app/dashboard.py`. Choose the OpenCV or YOLO method in the sidebar, upload images, and inspect batch, statistics, and evaluation views. Statistics are read from `data/inspection_log.db`.

## Results

These are real results from the generated data and the evaluation command in this repository. Regenerate the data and run the evaluator to reproduce them. Threshold selection uses only the tune set; the values below and the confusion matrix use the held-out test set. Synthetic results are not a measure of factory performance.

| Metric | Held-out test |
|---|---:|
| Images | 60 |
| Accuracy | 0.983 |
| Precision | 1.000 |
| Recall | 0.967 |
| F1 | 0.983 |

![Held-out confusion matrix](reports/figures/confusion_matrix.png)

Threshold 12 and minimum contour area 25 were selected on the 140-image tune split. The held-out split had one missed low-contrast scratch (`surface_0078.png`) and no false positives. This result is still limited to simple generated signals and is not evidence of factory performance. Faint or low-contrast defects may be missed, and textured regions may be flagged on real material.

The confusion matrix is `[[30, 0], [1, 29]]` in the order `[[true clean, false defect], [missed defect, detected defect]]`. Misclassified filenames and all evaluation settings are recorded in `reports/metrics.json`.

## How to run

Python 3.11 or newer is required.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/generate_samples.py
python scripts/run_evaluation.py
pytest -q
python scripts/detect_cli.py data/samples --method yolo
streamlit run app/dashboard.py
```

The first YOLO inference downloads `yolov8n.pt`. The weight file is excluded from git. To run the classical pipeline from the CLI instead, use `python scripts/detect_cli.py data/samples --method opencv`.

## QA testing

The pytest suite covers known clean/defective images, small regions, noisy and invalid inputs, grayscale/alpha inputs, large-image processing time, metrics, SQLite logging, and the YOLO wrapper with a mocked model. The YOLO wrapper test does not download weights. See [docs/qa_test_plan.md](docs/qa_test_plan.md) for test cases and actual run status.

## Project structure

```text
app/                 Streamlit dashboard
data/samples/        Small self-generated YOLO demo scenes
data/synthetic/      Generated labelled inspection data (git-ignored)
docs/                QA test plan
reports/             Evaluation JSON and figures
scripts/             Dataset, evaluation, and CLI entry points
src/vision_qa/       Detection, evaluation, configuration, and logging
tests/               Offline pytest suite
```

## Limitations and next steps

- The surface dataset is synthetic and intentionally simple; real lighting, materials, and defect variation are not represented.
- Classical contours can miss low-contrast or overlapping defects and can flag texture as a defect.
- YOLO is a general object detector, not a custom surface-defect detector.
- A production system needs representative labelled data, a custom-trained model, camera calibration, confidence/threshold validation, and operational monitoring.

## License

MIT. See [LICENSE](LICENSE). Ultralytics model weights have separate distribution terms; they are downloaded by Ultralytics and are not included here.
