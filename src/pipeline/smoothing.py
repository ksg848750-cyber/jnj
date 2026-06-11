import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from pathlib import Path
import json

def apply_smoothing(input_parquet: Path, output_dir: Path, fps: float):
    df = pd.read_parquet(input_parquet)
    smoothed_df = df.copy()
    
    # Calculate window length based on fps (roughly 0.15 seconds)
    window_length = int(fps * 0.15)
    if window_length % 2 == 0:
        window_length += 1
    if window_length < 5:
        window_length = 5
        
    polyorder = 2
    
    total_frames = len(df)
    
    # Pre-process: Interpolate low visibility points before smoothing
    for i in range(33):
        v_col = f'v_{i}'
        x_col = f'x_{i}'
        y_col = f'y_{i}'
        z_col = f'z_{i}'
        
        if v_col in smoothed_df.columns and x_col in smoothed_df.columns:
            # Base visibility mask
            mask = smoothed_df[v_col] < 0.5
            
            # Anatomical Outlier Rejection: Face landmarks (0-10) cannot be below the shoulders (11, 12)
            if i <= 10 and 'y_11' in smoothed_df.columns and 'y_12' in smoothed_df.columns:
                shoulder_y_max = smoothed_df[['y_11', 'y_12']].max(axis=1)
                anatomical_mask = smoothed_df[y_col] > shoulder_y_max
                mask = mask | anatomical_mask
                
            smoothed_df.loc[mask, [x_col, y_col, z_col]] = np.nan
            
            # Interpolate missing values linearly
            smoothed_df[x_col] = smoothed_df[x_col].interpolate(method='linear', limit_direction='both')
            smoothed_df[y_col] = smoothed_df[y_col].interpolate(method='linear', limit_direction='both')
            smoothed_df[z_col] = smoothed_df[z_col].interpolate(method='linear', limit_direction='both')
    
    # SYNTHESIZE HEAD CENTER
    # Target face nodes: Nose (0), Left Eye (2), Right Eye (5), Left Ear (7), Right Ear (8)
    face_nodes = [0, 2, 5, 7, 8]
    
    head_x_cols = [f'x_{i}' for i in face_nodes]
    head_y_cols = [f'y_{i}' for i in face_nodes]
    
    # We want to know how many frames had ALL face landmarks rejected
    # Wait, in the pre-process step above, we already set bad ones to NaN and interpolated.
    # To find out if a frame was completely rejected originally, we check the original dataframe!
    rejected_frames = 0
    head_center_x = np.zeros(total_frames)
    head_center_y = np.zeros(total_frames)
    
    for idx in range(total_frames):
        valid_x = []
        valid_y = []
        for i in face_nodes:
            v_val = df.loc[idx, f'v_{i}']
            y_val = df.loc[idx, f'y_{i}']
            x_val = df.loc[idx, f'x_{i}']
            # Apply same filter logic to raw data to see if it was valid
            is_valid = True
            if pd.isna(v_val) or v_val < 0.5:
                is_valid = False
            
            shoulder_y11 = df.loc[idx, 'y_11'] if not pd.isna(df.loc[idx, 'y_11']) else 0
            shoulder_y12 = df.loc[idx, 'y_12'] if not pd.isna(df.loc[idx, 'y_12']) else 0
            shoulder_max = max(shoulder_y11, shoulder_y12)
            if shoulder_max > 0 and y_val > shoulder_max:
                is_valid = False
                
            if is_valid:
                valid_x.append(x_val)
                valid_y.append(y_val)
                
        if len(valid_x) > 0:
            head_center_x[idx] = np.mean(valid_x)
            head_center_y[idx] = np.mean(valid_y)
        else:
            head_center_x[idx] = np.nan
            head_center_y[idx] = np.nan
            rejected_frames += 1

    smoothed_df['head_center_x'] = head_center_x
    smoothed_df['head_center_y'] = head_center_y
    
    # Motion Continuity Validation
    # If head jumps more than 5% of frame in 1 frame (without body moving), reject it.
    # A simple way: check Euclidean distance between consecutive head centers.
    for idx in range(1, total_frames):
        if not pd.isna(smoothed_df.loc[idx, 'head_center_x']) and not pd.isna(smoothed_df.loc[idx-1, 'head_center_x']):
            dx = smoothed_df.loc[idx, 'head_center_x'] - smoothed_df.loc[idx-1, 'head_center_x']
            dy = smoothed_df.loc[idx, 'head_center_y'] - smoothed_df.loc[idx-1, 'head_center_y']
            dist = np.sqrt(dx**2 + dy**2)
            if dist > 0.05: # 5% of frame in 1/30th of a second
                # Check if body also moved that much (e.g. shoulders)
                dx_s = smoothed_df.loc[idx, 'x_11'] - smoothed_df.loc[idx-1, 'x_11']
                dy_s = smoothed_df.loc[idx, 'y_11'] - smoothed_df.loc[idx-1, 'y_11']
                dist_s = np.sqrt(dx_s**2 + dy_s**2)
                if dist > dist_s * 2: # Head moved >2x more than body
                    smoothed_df.loc[idx, 'head_center_x'] = np.nan
                    smoothed_df.loc[idx, 'head_center_y'] = np.nan
                    rejected_frames += 1
    
    interpolated_frames = rejected_frames
    tracking_quality = 100.0
    if total_frames > 0:
        tracking_quality = ((total_frames - rejected_frames) / total_frames) * 100.0

    # Calculate Shoulder Midpoints
    shoulder_mid_x = (smoothed_df['x_11'] + smoothed_df['x_12']) / 2.0
    shoulder_mid_y = (smoothed_df['y_11'] + smoothed_df['y_12']) / 2.0

    # Calculate Dynamic Neck Offset from valid face frames
    valid_head_mask = ~smoothed_df['head_center_x'].isna()
    if valid_head_mask.any():
        offset_x = smoothed_df.loc[valid_head_mask, 'head_center_x'] - shoulder_mid_x[valid_head_mask]
        offset_y = smoothed_df.loc[valid_head_mask, 'head_center_y'] - shoulder_mid_y[valid_head_mask]
        median_offset_x = np.nanmedian(offset_x)
        median_offset_y = np.nanmedian(offset_y)
    else:
        median_offset_x = 0
        median_offset_y = -0.15 # rough guess if literally 0 frames were valid

    # Generate Shoulder-Derived Head Proxy
    head_proxy_x = shoulder_mid_x + median_offset_x
    head_proxy_y = shoulder_mid_y + median_offset_y

    # Apply Fallbacks
    if tracking_quality < 50.0:
        # Video-Level Fallback: Face is fundamentally broken, overwrite entirely
        smoothed_df['head_center_x'] = head_proxy_x
        smoothed_df['head_center_y'] = head_proxy_y
    else:
        # Frame-Level Fallback: Replace only the rejected/missing frames with the proxy
        smoothed_df['head_center_x'] = smoothed_df['head_center_x'].fillna(head_proxy_x)
        smoothed_df['head_center_y'] = smoothed_df['head_center_y'].fillna(head_proxy_y)

    # Finally, interpolate any remaining NaNs (e.g. if shoulders were also missing)
    smoothed_df['head_center_x'] = smoothed_df['head_center_x'].interpolate(method='linear', limit_direction='both')
    smoothed_df['head_center_y'] = smoothed_df['head_center_y'].interpolate(method='linear', limit_direction='both')

    # Apply Savitzky-Golay
    for col in smoothed_df.columns:
        if col.startswith(('x_', 'y_', 'z_', 'head_center_')):
            try:
                if len(smoothed_df[col].dropna()) > window_length:
                    smoothed_df[col] = savgol_filter(smoothed_df[col], window_length, polyorder)
            except Exception as e:
                pass # Fallback to unsmoothed if too short
                
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "smoothed_landmarks.parquet"
    smoothed_df.to_parquet(out_file, index=False)
        
    tracking_metrics = {
        "head_tracking_quality": round(tracking_quality, 2),
        "interpolated_head_frames": interpolated_frames,
        "rejected_head_frames": rejected_frames
    }
    
    # Save metrics JSON just in case
    with open(output_dir / "tracking_metrics.json", "w") as f:
        json.dump(tracking_metrics, f, indent=4)
    
    return smoothed_df, tracking_metrics
