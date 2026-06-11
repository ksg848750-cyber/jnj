import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json

def plot_head_proxy(video_out_dir: Path):
    parquet_file = video_out_dir / "smoothed_landmarks.parquet"
    raw_parquet_file = video_out_dir / "raw_landmarks.parquet"
    phase_file = video_out_dir / "phase_segments.json"
    
    if not parquet_file.exists() or not phase_file.exists():
        print(f"Data missing in {video_out_dir}")
        return
        
    df = pd.read_parquet(parquet_file)
    raw_df = pd.read_parquet(raw_parquet_file)
    with open(phase_file, "r") as f:
        phases = json.load(f)
        
    if "error" in phases or phases.get("status") == "REVIEW_REQUIRED":
        print("Cannot plot, video has invalid phases")
        return
        
    swing_start = phases["swing"]["start_frame"]
    swing_end = phases["swing"]["end_frame"]
    
    # Calculate Shoulder Midpoints
    shoulder_mid_y = (df['y_11'] + df['y_12']) / 2.0
    
    # Calculate offset
    # Reconstruct raw head center exactly as smoothing does
    face_nodes = [0, 2, 5, 7, 8]
    raw_head_center_y = []
    
    for idx in range(len(raw_df)):
        valid_y = []
        for i in face_nodes:
            v_val = raw_df.loc[idx, f'v_{i}']
            y_val = raw_df.loc[idx, f'y_{i}']
            is_valid = True
            if pd.isna(v_val) or v_val < 0.5:
                is_valid = False
            
            shoulder_y11 = raw_df.loc[idx, 'y_11'] if not pd.isna(raw_df.loc[idx, 'y_11']) else 0
            shoulder_y12 = raw_df.loc[idx, 'y_12'] if not pd.isna(raw_df.loc[idx, 'y_12']) else 0
            shoulder_max = max(shoulder_y11, shoulder_y12)
            if shoulder_max > 0 and y_val > shoulder_max:
                is_valid = False
                
            if is_valid:
                valid_y.append(y_val)
        
        if len(valid_y) > 0:
            raw_head_center_y.append(sum(valid_y)/len(valid_y))
        else:
            raw_head_center_y.append(None)
            
    raw_head_y_s = pd.Series(raw_head_center_y)
    
    offset_y = raw_head_y_s - shoulder_mid_y
    median_offset_y = offset_y.median()
    
    proxy_y = shoulder_mid_y + median_offset_y
    
    plt.figure(figsize=(10, 6))
    
    # Plot from swing start to end
    frames = range(swing_start, swing_end + 1)
    
    plt.plot(frames, raw_head_y_s.loc[swing_start:swing_end], 'o-', color='red', label='Raw Facial Head Center Y', markersize=4, alpha=0.6)
    plt.plot(frames, proxy_y.loc[swing_start:swing_end], 'x-', color='blue', label='Shoulder-Derived Head Proxy Y', linewidth=2)
    plt.plot(frames, df['head_center_y'].loc[swing_start:swing_end], '--', color='green', label='Final Pipeline Output Y', linewidth=2)
    
    plt.title("Head Proxy Fallback Comparison")
    plt.xlabel("Frame")
    plt.ylabel("Normalized Y Position")
    plt.legend()
    plt.grid(True)
    
    out_img = video_out_dir / "head_proxy_comparison.png"
    plt.savefig(out_img)
    print(f"Saved plot to {out_img}")

if __name__ == "__main__":
    target = Path("processed_data/Virat Kohli/WhatsApp Video 2026-06-05 at 12.29.07 AM")
    plot_head_proxy(target)
