from vision_qa.inspection_log import InspectionLog


def test_inspection_log_round_trip(tmp_path) -> None:
    log = InspectionLog(tmp_path / "inspection.db")
    log.log_inspection(
        "part.png",
        "opencv",
        "DEFECT",
        2,
        {"scratch": 1, "spot": 1},
        timestamp="2026-01-02T03:04:05+00:00",
    )
    rows = log.read_inspections()
    assert rows == [
        {
            "timestamp": "2026-01-02T03:04:05+00:00",
            "filename": "part.png",
            "method": "opencv",
            "verdict": "DEFECT",
            "defect_count": 2,
            "defect_types": {"scratch": 1, "spot": 1},
        }
    ]
