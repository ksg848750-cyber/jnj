import cv2
import pandas as pd
import json
import numpy as np
from pathlib import Path

def draw_skeleton(frame, frame_data):
    # MediaPipe pose connections
    connections = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
        (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32),
        (27, 31), (28, 32)
    ]
    
    h, w, _ = frame.shape
    
    # Draw points
    points = {}
    for i in range(33):
        x_col = f'x_{i}'
        y_col = f'y_{i}'
        v_col = f'v_{i}'
        if x_col in frame_data and not np.isnan(frame_data[x_col]):
            x = int(frame_data[x_col] * w)
            y = int(frame_data[y_col] * h)
            vis = frame_data[v_col] if v_col in frame_data else 1.0
            if vis > 0.5:
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                points[i] = (x, y)
                
    # Draw connections
    for p1, p2 in connections:
        if p1 in points and p2 in points:
            cv2.line(frame, points[p1], points[p2], (255, 0, 0), 2)
            
    return frame

def generate_debug_video(video_path: Path, smoothed_parquet: Path, phase_json: Path, output_dir: Path):
    df = pd.read_parquet(smoothed_parquet)
    with open(phase_json, "r") as f:
        phases = json.load(f)
        
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out_file = output_dir / f"{video_path.stem}_debug.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(str(out_file), fourcc, fps, (w, h))
    
    # Pre-calculate motion score (hand velocity)
    dt = 1.0 / fps if fps > 0 else 1.0
    if 'y_15' in df.columns:
        hand_y = (df['y_15'] + df['y_16']) / 2.0
        hand_x = (df['x_15'] + df['x_16']) / 2.0
        vel_y = np.gradient(hand_y, dt)
        vel_x = np.gradient(hand_x, dt)
        motion_scores = np.sqrt(vel_x**2 + vel_y**2)
    else:
        motion_scores = np.zeros(len(df))
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx < len(df):
            frame_data = df.iloc[frame_idx]
            frame = draw_skeleton(frame, frame_data)
            
            # Determine Phase
            current_phase = "Unknown"
            if "error" not in phases:
                for phase_name, bounds in phases.items():
                    if type(bounds) == dict and "start_frame" in bounds:
                        if bounds["start_frame"] <= frame_idx <= bounds["end_frame"]:
                            current_phase = phase_name.upper()
                            break
            else:
                current_phase = "REJECTED"
                
            motion_score = motion_scores[frame_idx]
            
            # Overlay text
            cv2.putText(frame, f"Frame: {frame_idx}/{len(df)-1}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Phase: {current_phase}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Motion Score: {motion_score:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
        out.write(frame)
        frame_idx += 1
        
    cap.release()
    out.release()
    return out_file
