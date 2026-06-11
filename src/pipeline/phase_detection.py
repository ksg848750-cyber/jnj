import pandas as pd
import numpy as np
import json
from pathlib import Path

def detect_phases(input_parquet: Path, output_dir: Path, fps: float):
    """
    Detects the 6 precise cricket shot phases.
    Robustly handles cropped videos where Setup or Trigger might be missing.
    """
    df = pd.read_parquet(input_parquet)
    
    if df.empty:
        return {"error": "Empty dataframe"}
        
    total_frames = len(df)
    dt = 1.0 / fps if fps > 0 else 1.0

    if 'y_15' not in df.columns:
        return {"error": "Hand landmarks not found"}
        
    hand_y = (df['y_15'] + df['y_16']) / 2.0
    hand_x = (df['x_15'] + df['x_16']) / 2.0

    hand_vel_y = np.gradient(hand_y, dt)
    hand_vel_x = np.gradient(hand_x, dt)
    hand_vel_mag = np.sqrt(hand_vel_x**2 + hand_vel_y**2)
    
    # ---------------------------------------------------------
    # 1. IMPACT & DOWNSWING DETECTION
    # ---------------------------------------------------------
    # In wild/cropped datasets, max velocity is the most stable anchor.
    # The downswing contains the highest velocity just before impact.
    impact_frame = int(np.argmax(hand_vel_mag))
    
    # ---------------------------------------------------------
    # 2. BACKLIFT PEAK DETECTION (Start of Downswing)
    # ---------------------------------------------------------
    # Highest physical point of hands (min Y) before impact.
    # We search backwards up to 1 second.
    bl_search_start = max(0, impact_frame - int(fps * 1.0))
    if impact_frame > bl_search_start:
        backlift_peak_frame = int(hand_y.iloc[bl_search_start:impact_frame].idxmin())
    else:
        backlift_peak_frame = 0
        
    # ---------------------------------------------------------
    # 3. BACKLIFT START DETECTION
    # ---------------------------------------------------------
    # When did the hands start their continuous ascent to the peak?
    # We walk backward from backlift_peak_frame until the hands are lower (higher Y)
    # or until we find a local maximum in Y (lowest physical point).
    backlift_start_frame = 0
    if backlift_peak_frame > 0:
        for i in range(backlift_peak_frame, 0, -1):
            if hand_y.iloc[i-1] < hand_y.iloc[i]: # hands are higher in the previous frame -> we found the start of the raise
                backlift_start_frame = i
                break
                
    # ---------------------------------------------------------
    # 4. TRIGGER & SETUP DETECTION
    # ---------------------------------------------------------
    # Trigger is the initial foot/hand movement before backlift.
    # If the video is cropped tight, Setup might be 0 frames.
    front_foot_x = df['x_27']
    front_foot_y = df['y_27']
    ff_vel_x = np.gradient(front_foot_x, dt)
    ff_vel_y = np.gradient(front_foot_y, dt)
    ff_vel_mag = np.sqrt(ff_vel_x**2 + ff_vel_y**2)
    
    trigger_start_frame = 0
    if backlift_start_frame > 5:
        # We actually have a pre-backlift phase. Find when feet or hands started moving.
        trigger_signal = hand_vel_mag[:backlift_start_frame] + ff_vel_mag[:backlift_start_frame]
        baseline = np.mean(trigger_signal[:3])
        threshold = baseline + 0.1 * (np.max(trigger_signal) - baseline + 0.001)
        
        for i in range(backlift_start_frame):
            if trigger_signal[i] > threshold:
                trigger_start_frame = i
                break

    # ---------------------------------------------------------
    # 5. FOLLOW THROUGH END DETECTION
    # ---------------------------------------------------------
    follow_through_end = total_frames - 1
    if impact_frame < total_frames - 1:
        peak_vel = hand_vel_mag[impact_frame]
        for i in range(impact_frame + 2, total_frames):
            if hand_vel_mag[i] < 0.2 * peak_vel:
                follow_through_end = i
                break

    # ---------------------------------------------------------
    # COMPILE THE 6 PHASES (Safe Clamping)
    # ---------------------------------------------------------
    
    trigger_start_frame = max(0, min(trigger_start_frame, backlift_start_frame))
    backlift_start_frame = max(trigger_start_frame, min(backlift_start_frame, backlift_peak_frame))
    backlift_peak_frame = max(backlift_start_frame, min(backlift_peak_frame, impact_frame))
    impact_frame = max(backlift_peak_frame, min(impact_frame, follow_through_end))
    
    phases = {
        "setup": {
            "start_frame": 0,
            "end_frame": max(0, trigger_start_frame - 1)
        },
        "trigger": {
            "start_frame": trigger_start_frame,
            "end_frame": max(trigger_start_frame, backlift_start_frame - 1)
        },
        "backlift": {
            "start_frame": backlift_start_frame,
            "end_frame": max(backlift_start_frame, backlift_peak_frame - 1)
        },
        "downswing": {
            "start_frame": backlift_peak_frame,
            "end_frame": max(backlift_peak_frame, impact_frame - 1)
        },
        "impact": {
            "start_frame": impact_frame,
            "end_frame": impact_frame
        },
        "follow_through": {
            "start_frame": min(total_frames - 1, impact_frame + 1),
            "end_frame": follow_through_end
        }
    }
    
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "phase_segments.json"
    with open(out_file, "w") as f:
        json.dump(phases, f, indent=4)
        
    return phases
