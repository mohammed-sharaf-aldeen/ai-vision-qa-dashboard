# QA test plan

Run the automated checks with `pytest -q`. The results below are populated from the project test run (13 passed); "Passed" means the listed behavior was exercised by pytest or the documented local inference run.

| ID | Description | Expected | Actual/status |
|---|---|---|---|
| QA-01 | Inspect a clean synthetic surface fixture | PASS with no detections | Passed: pytest |
| QA-02 | Inspect a synthetic surface with a known drawn scratch | At least one region is detected | Passed: pytest |
| QA-03 | Inspect a tiny isolated speck below minimum area | No detection | Passed: pytest |
| QA-04 | Inspect a high-noise surface | Returns a result without crashing | Passed: pytest |
| QA-05 | Read an empty or invalid image | Clear `ValueError`, no crash | Passed: pytest |
| QA-06 | Inspect a grayscale image | Accepted and annotated as BGR | Passed: pytest |
| QA-07 | Inspect an alpha-channel image | Accepted and annotated as BGR | Passed: pytest |
| QA-08 | Inspect a 2048 × 2048 image | Completes within the test's 5-second limit | Passed: pytest |
| QA-09 | Calculate metrics on known labels | Exact precision, recall, F1, and confusion matrix | Passed: pytest |
| QA-10 | Append and read inspection history | SQLite round-trip preserves method, verdict, count, and types | Passed: pytest |
| QA-11 | Run YOLO wrapper with a mocked model | Parses classes/boxes and forwards confidence without network access | Passed: pytest |
| QA-12 | Run YOLO CLI against generated sample scenes | Completes and reports actual detections (possibly none) | Passed: one false `stop sign` on the apple illustration; no detections on the other three scenes |
