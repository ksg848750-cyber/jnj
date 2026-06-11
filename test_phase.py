import json
from pathlib import Path
from src.pipeline.phase_detection import detect_phases

job_id = "9f634e91"
stem_name = "9f634e91_WhatsApp Video 2026-06-08 at 4.17.58 PM"
input_parquet = Path("api_outputs") / job_id / stem_name / "smoothed_landmarks.parquet"
output_dir = Path("api_outputs") / job_id / stem_name

if input_parquet.exists():
    phases = detect_phases(input_parquet, output_dir, 30.0)
    print(json.dumps(phases, indent=4))
else:
    print("File not found")
