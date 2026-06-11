import json
from pathlib import Path
from src.pipeline.metric_calculation import calculate_metrics

job_id = "9f634e91"
stem_name = "9f634e91_WhatsApp Video 2026-06-08 at 4.17.58 PM"
parquet_path = Path("api_outputs") / job_id / stem_name / "smoothed_landmarks.parquet"
phase_json = Path("api_outputs") / job_id / stem_name / "phase_segments.json"
output_dir = Path("api_outputs") / job_id / stem_name

if parquet_path.exists() and phase_json.exists():
    metrics = calculate_metrics(parquet_path, phase_json, {"fps": 30}, output_dir)
    print(json.dumps(metrics, indent=4))
else:
    print("Files not found")
