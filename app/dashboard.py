"""Streamlit dashboard for surface inspection and object counting."""

import json
import hashlib
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision_qa.defects import detect_defects
from vision_qa.inspection_log import InspectionLog
from vision_qa.yolo_detector import count_by_class, detect_objects

st.set_page_config(page_title="Vision QA dashboard", page_icon=":material/visibility:", layout="wide")
st.title("Vision QA dashboard")
st.caption("Synthetic surface inspection and general-purpose object detection.")

with st.sidebar:
    st.header("Inspection settings")
    method = st.selectbox("Detection method", ["OpenCV defects", "YOLO objects"])
    threshold = st.slider("OpenCV threshold", min_value=4, max_value=48, value=12, step=1)
    min_area = st.slider("Minimum contour area", min_value=1, max_value=100, value=25, step=1)
    confidence = st.slider("YOLO confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)

section = st.segmented_control(
    "Dashboard section",
    ["Inspect", "Batch inspect", "Statistics", "Evaluation"],
    default="Inspect",
    key="dashboard_section",
)
if section is None:
    section = "Inspect"

log = InspectionLog()
st.session_state.setdefault("logged_uploads", set())


def decode_upload(uploaded_file: Any) -> np.ndarray:
    raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise ValueError(f"Unable to read image: {uploaded_file.name}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported image format: {uploaded_file.name}")
    return image


if section == "Inspect":
    st.subheader("Inspect images")
    uploaded_files = st.file_uploader(
        "Upload image files",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    for uploaded in uploaded_files:
        try:
            upload_signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
            original = decode_upload(uploaded)
            if method == "OpenCV defects":
                detections, annotated = detect_defects(original, threshold, min_area)
                verdict = "DEFECT" if detections else "PASS"
                rows = detections
                method_name = "opencv"
                defect_types = dict(Counter(item["type"] for item in detections))
            else:
                detections, annotated = detect_objects(original, confidence=confidence)
                verdict = "OBJECTS_FOUND" if detections else "NO_OBJECTS"
                rows = detections
                method_name = "yolo"
                defect_types = count_by_class(detections)
            left, right = st.columns(2)
            left.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption=f"Original: {uploaded.name}", alt=f"Original uploaded image {uploaded.name}")
            right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated detections", alt=f"Annotated detections in {uploaded.name}")
            st.badge(verdict, icon=":material/check_circle:" if verdict in ("PASS", "NO_OBJECTS") else ":material/warning:")
            st.caption(f"{len(rows)} detection(s)")
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, alt=f"Detection coordinates and classes for {uploaded.name}")
            else:
                st.info("No regions or objects met the selected settings.")
            signature = (
                upload_signature,
                method_name,
                threshold,
                min_area,
                confidence if method_name == "yolo" else None,
            )
            if signature not in st.session_state.logged_uploads:
                log.log_inspection(uploaded.name, method_name, verdict, len(rows), defect_types)
                st.session_state.logged_uploads.add(signature)
        except (ValueError, cv2.error) as error:
            st.error(str(error), icon=":material/error:")

elif section == "Batch inspect":
    st.subheader("Batch inspect synthetic images")
    synthetic_dir = ROOT / "data" / "synthetic"
    st.caption(f"Folder: {synthetic_dir}")
    if st.button("Run batch inspection", type="primary"):
        image_paths = sorted(
            path for path in synthetic_dir.glob("*.png")
        ) if synthetic_dir.is_dir() else []
        if not image_paths:
            st.error("No synthetic images found. Run `python scripts/generate_samples.py` first.")
        else:
            completed = 0
            for path in image_paths:
                try:
                    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Unable to read image: {path.name}")
                    if method == "OpenCV defects":
                        detections, _ = detect_defects(image, threshold, min_area)
                        verdict = "DEFECT" if detections else "PASS"
                        categories = dict(Counter(item["type"] for item in detections))
                        method_name = "opencv"
                    else:
                        detections, _ = detect_objects(image, confidence=confidence)
                        verdict = "OBJECTS_FOUND" if detections else "NO_OBJECTS"
                        categories = count_by_class(detections)
                        method_name = "yolo"
                    log.log_inspection(path.name, method_name, verdict, len(detections), categories)
                    completed += 1
                except (ValueError, cv2.error) as error:
                    st.error(str(error))
            st.success(f"Logged {completed} of {len(image_paths)} images.")

elif section == "Statistics":
    st.subheader("Inspection statistics")
    records = log.to_dataframe()
    if records.empty:
        st.info("No inspections have been logged yet.")
    else:
        total = len(records)
        failed = int((~records["verdict"].isin(["PASS", "NO_OBJECTS"])).sum())
        pass_rate = 100 * (total - failed) / total
        with st.container(horizontal=True):
            st.metric("Inspections", total, border=True)
            st.metric("Pass rate", f"{pass_rate:.1f}%", border=True)
            st.metric("Flagged inspections", failed, border=True)

        type_counts: Counter[str] = Counter()
        for value in records["defect_types"]:
            type_counts.update(json.loads(value) if isinstance(value, str) else value)
        if type_counts:
            by_type = pd.DataFrame(
                {"defect_type": list(type_counts), "count": list(type_counts.values())}
            )
            st.echarts_chart(
                {
                    "dataset": {"source": by_type},
                    "tooltip": {},
                    "xAxis": {"type": "category"},
                    "yAxis": {},
                    "series": [{"type": "bar", "encode": {"x": "defect_type", "y": "count"}}],
                },
                alt="Counts of detected defect and object classes",
            )
        records["timestamp"] = pd.to_datetime(records["timestamp"], utc=True, errors="coerce")
        timeline = (
            records.dropna(subset=["timestamp"])
            .assign(day=lambda frame: frame["timestamp"].dt.strftime("%Y-%m-%d"))
            .groupby("day", as_index=False)
            .size()
            .rename(columns={"size": "inspections"})
        )
        if not timeline.empty:
            st.echarts_chart(
                {
                    "dataset": {"source": timeline},
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "category"},
                    "yAxis": {},
                    "series": [{"type": "line", "encode": {"x": "day", "y": "inspections"}}],
                },
                alt="Number of inspections logged each day",
            )
        st.dataframe(
            records.drop(columns=["defect_types"]),
            hide_index=True,
            alt="Recent image inspections with method, verdict, and timestamp",
        )

elif section == "Evaluation":
    st.subheader("Held-out evaluation")
    metrics_path = ROOT / "reports" / "metrics.json"
    if not metrics_path.exists():
        st.info("No evaluation report found. Generate the dataset and run `python scripts/run_evaluation.py`.")
    else:
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        results = report["test_metrics"]
        metrics_columns = st.columns(4)
        for column, label, key in zip(
            metrics_columns,
            ("Accuracy", "Precision", "Recall", "F1"),
            ("accuracy", "precision", "recall", "f1"),
        ):
            column.metric(label, f"{results[key]:.3f}", border=True)
        st.caption(
            f"Test set: {report['dataset']['test_images']} images; "
            f"threshold {report['parameters']['threshold']}, "
            f"minimum area {report['parameters']['min_area']}."
        )
        matrix_path = ROOT / "reports" / "figures" / "confusion_matrix.png"
        if matrix_path.exists():
            st.image(str(matrix_path), caption="Confusion matrix for the held-out test split", alt="Confusion matrix showing actual and predicted clean and defective images")
        errors = results.get("misclassified", [])
        if errors:
            st.dataframe(pd.DataFrame(errors), hide_index=True, alt="Images misclassified in the held-out evaluation")
