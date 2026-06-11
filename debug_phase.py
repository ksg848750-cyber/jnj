import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_vel(job_id, stem_name):
    parquet_path = Path("api_outputs") / job_id / stem_name / "smoothed_landmarks.parquet"
    if not parquet_path.exists():
        print("Parquet not found:", parquet_path)
        return
        
    df = pd.read_parquet(parquet_path)
    
    hand_y = (df['y_15'] + df['y_16']) / 2.0
    hand_x = (df['x_15'] + df['x_16']) / 2.0
    
    # Let's say fps = 30
    dt = 1.0 / 30.0
    hand_y_vel = np.gradient(hand_y, dt)
    hand_x_vel = np.gradient(hand_x, dt)
    hand_vel_mag = np.sqrt(hand_x_vel**2 + hand_y_vel**2)
    
    plt.figure(figsize=(10, 5))
    plt.plot(hand_vel_mag, label="Hand Velocity")
    
    max_vel_frame = int(np.argmax(hand_vel_mag))
    plt.axvline(x=max_vel_frame, color='red', linestyle='--', label=f"Max Vel = {max_vel_frame}")
    
    plt.title(f"Hand Velocity for {stem_name}")
    plt.xlabel("Frame")
    plt.ylabel("Velocity")
    plt.legend()
    plt.savefig("api_outputs/debug_vel_plot.png")
    print(f"Max velocity frame: {max_vel_frame}")
    print("Plot saved to api_outputs/debug_vel_plot.png")

plot_vel("9f634e91", "9f634e91_WhatsApp Video 2026-06-08 at 4.17.58 PM")
