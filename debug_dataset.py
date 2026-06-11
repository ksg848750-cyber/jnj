import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def debug_video(player, video_name):
    parquet_path = Path(f"processed_data/{player}/{video_name}/smoothed_landmarks.parquet")
    if not parquet_path.exists():
        print("Not found:", parquet_path)
        return
        
    df = pd.read_parquet(parquet_path)
    fps = 30.0
    dt = 1.0 / fps
    
    hand_y = (df['y_15'] + df['y_16']) / 2.0
    hand_x = (df['x_15'] + df['x_16']) / 2.0
    
    vel_x = np.gradient(hand_x, dt)
    vel_y = np.gradient(hand_y, dt)
    vel_mag = np.sqrt(vel_x**2 + vel_y**2)
    accel = np.gradient(vel_mag, dt)
    
    peak_vel_frame = int(np.argmax(vel_mag))
    print(f"[{player}/{video_name}]")
    print(f"Total Frames: {len(df)}")
    print(f"Max Velocity Frame (Old Impact): {peak_vel_frame}")
    
    # Impulse logic that failed
    window_frames = max(5, int(fps * 0.15))
    search_start = max(0, peak_vel_frame - window_frames)
    search_end = min(len(df), peak_vel_frame + window_frames)
    
    if search_end > search_start:
        impact_offset = int(np.argmin(accel[search_start:search_end]))
        impact_frame = search_start + impact_offset
    else:
        impact_frame = peak_vel_frame
        
    print(f"New Impulse Impact Frame: {impact_frame}")
    print("-" * 50)

debug_video("joe root", "07")
debug_video("Steve Smith", "87")
debug_video("Virat Kohli", "88")
