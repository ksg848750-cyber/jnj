import pandas as pd
import numpy as np
import json
from pathlib import Path

def get_shoulder_width(df, frame_idx):
    """Calculates the 2D pixel distance between left and right shoulder landmarks."""
    if 'x_11' in df.columns and 'x_12' in df.columns:
        x11, y11 = df.loc[frame_idx, 'x_11'], df.loc[frame_idx, 'y_11']
        x12, y12 = df.loc[frame_idx, 'x_12'], df.loc[frame_idx, 'y_12']
        width = np.sqrt((x11 - x12)**2 + (y11 - y12)**2)
        return max(width, 1.0) # Prevent division by zero
    return 1.0

def calculate_metrics(smoothed_parquet: Path, phase_json: Path, video_metadata: dict, output_dir: Path):
    """
    Calculates normalized cricket-specific biomechanical metrics (Layer 2 & 4).
    Uses the precise 6-phase model and standardizes all distances to Body Ratios (Shoulder Width).
    """
    df = pd.read_parquet(smoothed_parquet)
    with open(phase_json, "r") as f:
        phases = json.load(f)
        
    if "error" in phases:
        return phases 
        
    # Extract Phases
    setup_start = phases["setup"]["start_frame"]
    trigger_start = phases["trigger"]["start_frame"]
    downswing_start = phases["downswing"]["start_frame"]
    impact_frame = phases["impact"]["start_frame"]
    
    # Base Reference Frame for Normalization (Impact Frame)
    ref_shoulder_width = get_shoulder_width(df, impact_frame)
    
    # ---------------------------------------------------------
    # Metric 1: Head Stability (Trigger -> Impact)
    # ---------------------------------------------------------
    if 'head_center_x' in df.columns and 'head_center_y' in df.columns:
        head_x = df.loc[trigger_start:impact_frame, 'head_center_x'].values
        head_y = df.loc[trigger_start:impact_frame, 'head_center_y'].values
        
        t = np.arange(len(head_x))
        if len(t) > 1:
            px = np.polyfit(t, head_x, 1)
            py = np.polyfit(t, head_y, 1)
            err_x = np.var(head_x - np.polyval(px, t))
            err_y = np.var(head_y - np.polyval(py, t))
        else:
            err_x, err_y = 0.0, 0.0
            
        # Normalize variance using Shoulder Width
        head_stability_score = float((err_x + err_y) / ref_shoulder_width)
    else:
        head_stability_score = 0.0
        
    # ---------------------------------------------------------
    # Metric 2: Spine Lean (At Impact)
    # ---------------------------------------------------------
    if all(col in df.columns for col in ['x_11', 'y_11', 'x_12', 'y_12', 'x_23', 'y_23', 'x_24', 'y_24']):
        mid_shoulder_x = (df.loc[impact_frame, 'x_11'] + df.loc[impact_frame, 'x_12']) / 2.0
        mid_shoulder_y = (df.loc[impact_frame, 'y_11'] + df.loc[impact_frame, 'y_12']) / 2.0
        mid_hip_x = (df.loc[impact_frame, 'x_23'] + df.loc[impact_frame, 'x_24']) / 2.0
        mid_hip_y = (df.loc[impact_frame, 'y_23'] + df.loc[impact_frame, 'y_24']) / 2.0
        
        spine_vec_x = mid_shoulder_x - mid_hip_x
        spine_vec_y = mid_shoulder_y - mid_hip_y
        
        spine_mag = np.sqrt(spine_vec_x**2 + spine_vec_y**2)
        if spine_mag > 0:
            cos_theta = abs(spine_vec_y) / spine_mag
            cos_theta = max(min(cos_theta, 1.0), -1.0)
            spine_lean_deg = float(np.degrees(np.arccos(cos_theta)))
        else:
            spine_lean_deg = 0.0
    else:
        spine_lean_deg = 0.0
        
    # ---------------------------------------------------------
    # Metric 3: Base Width (At Setup)
    # ---------------------------------------------------------
    if 'x_27' in df.columns and 'x_28' in df.columns:
        front_x_setup = df.loc[setup_start, 'x_27']
        front_y_setup = df.loc[setup_start, 'y_27']
        back_x_setup = df.loc[setup_start, 'x_28']
        back_y_setup = df.loc[setup_start, 'y_28']
        
        base_width_raw = np.sqrt((front_x_setup - back_x_setup)**2 + (front_y_setup - back_y_setup)**2)
        
        # Normalize Base Width into a Body Ratio (e.g. 1.5x Shoulder Width)
        setup_shoulder_width = get_shoulder_width(df, setup_start)
        base_width_ratio = float(base_width_raw / setup_shoulder_width)
    else:
        base_width_ratio = 0.0

    # ---------------------------------------------------------
    # Metric 4: Weight Transfer (Setup -> Impact)
    # ---------------------------------------------------------
    # Measure the horizontal shift of the center of mass (mid-hip) relative to the base of support.
    if 'x_23' in df.columns and 'x_24' in df.columns:
        hip_x_setup = (df.loc[setup_start, 'x_23'] + df.loc[setup_start, 'x_24']) / 2.0
        hip_x_impact = (df.loc[impact_frame, 'x_23'] + df.loc[impact_frame, 'x_24']) / 2.0
        
        shift_raw = abs(hip_x_impact - hip_x_setup)
        # Normalize shift into a Body Ratio
        weight_transfer_ratio = float(shift_raw / ref_shoulder_width)
    else:
        weight_transfer_ratio = 0.0

    metrics = {
        "phases": phases, # Include phases so the frontend can display them if needed
        "head_stability_ratio": head_stability_score,
        "spine_lean_deg": spine_lean_deg,
        "base_width_ratio": base_width_ratio,
        "weight_transfer_ratio": weight_transfer_ratio
    }
    
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "metrics.json"
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=4)
        
    return metrics
