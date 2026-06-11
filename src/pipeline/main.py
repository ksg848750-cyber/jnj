import argparse
from pathlib import Path
from tqdm import tqdm

from view_validator import validate_and_extract_metadata
from pose_extraction import extract_pose_landmarks
from smoothing import apply_smoothing
from phase_detection import detect_phases
from metric_calculation import calculate_metrics
from debug_visualizer import generate_debug_video

def process_video(video_path: Path, output_base_dir: Path):
    video_out_dir = output_base_dir / video_path.parent.name / video_path.stem.strip()
    video_out_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = validate_and_extract_metadata(video_path, video_out_dir)
    
    if not metadata["is_valid"]:
        tqdm.write(f"[{video_path.name}] Invalid metadata. Skipping.")
        return None
        
    model_path = "pose_landmarker_full.task" 
    raw_df = extract_pose_landmarks(video_path, video_out_dir, model_asset_path=model_path)
    
    raw_parquet_path = video_out_dir / "raw_landmarks.parquet"
    smoothed_df, tracking_metrics = apply_smoothing(raw_parquet_path, video_out_dir, metadata["fps"])
    
    smoothed_parquet_path = video_out_dir / "smoothed_landmarks.parquet"
    phases = detect_phases(smoothed_parquet_path, video_out_dir, metadata["fps"])
    
    phase_json_path = video_out_dir / "phase_segments.json"
    
    # Generate debug video
    generate_debug_video(video_path, smoothed_parquet_path, phase_json_path, video_out_dir)
    
    # Metric Calc or Reject
    if phases.get("status") == "REVIEW_REQUIRED":
        return {
            "status": "REVIEW_REQUIRED",
            "reason": phases.get("reason", "Unknown"),
            "total_frames": metadata.get("total_frames", 0),
            "fps": metadata.get("fps", 0.0),
            "candidate_swing_start": phases.get("candidate_swing_start", ""),
            "candidate_swing_end": phases.get("candidate_swing_end", "")
        }
        
    metrics = calculate_metrics(smoothed_parquet_path, phase_json_path, metadata, video_out_dir)
    metrics.update(tracking_metrics)
    
    if "error" in phases:
        return {
            "status": "REJECTED",
            "reason": phases["error"],
            "total_frames": metadata.get("total_frames", 0),
            "fps": metadata.get("fps", 0.0)
        }
    
    # Flatten metrics for output
    result = {
        "status": "ACCEPTED",
        "total_frames": metadata.get("frame_count", 0),
        "fps": metadata.get("fps", 0.0),
        "reason": ""
    }
    result.update(metrics)
    
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cricket Analytics Stage 1 Pipeline")
    parser.add_argument("--videos", nargs="+", help="Paths to specific videos to process")
    parser.add_argument("--input_dir", type=str, help="Directory containing videos")
    parser.add_argument("--output_dir", type=str, default="processed_data", help="Output directory")
    
    args = parser.parse_args()
    
    out_dir = Path(args.output_dir)
    
    videos_to_process = []
    
    if args.videos:
        videos_to_process.extend([Path(v) for v in args.videos])
    elif args.input_dir:
        input_dir = Path(args.input_dir)
        videos_to_process.extend(list(input_dir.rglob("*.mp4")))
    else:
        print("Please provide --videos or --input_dir")
        exit(1)
        
    print(f"Found {len(videos_to_process)} videos to process.")
    
    all_results = []
    for video in tqdm(videos_to_process, desc="Overall Progress", unit="video"):
        result = process_video(video, out_dir)
        if result:
            result['video_name'] = video.name
            all_results.append(result)
            
    if all_results:
        print("\n" + "="*140)
        print(" "*55 + "PIPELINE EXECUTION SUMMARY")
        print("="*140)
        import pandas as pd
        df = pd.DataFrame(all_results)
        # Reorder columns
        front_cols = ['video_name', 'status', 'total_frames', 'fps', 'reason']
        other_cols = [c for c in df.columns if c not in front_cols]
        df = df[front_cols + other_cols]
        print(df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        print("="*140)
