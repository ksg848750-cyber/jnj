import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

videos = [
    "WhatsApp Video 2026-06-05 at 12.30.13 87",
    "WhatsApp Video 2026-06-05 at 12.30.13 AM",
    "WhatsApp Video 2026-06-05 at 12.30.13 ih",
    "WhatsApp Video 2026-06-05 at 12.30.14 AM",
    "WhatsApp Video 2026-06-05 at 12.30.15 AM09"
]

base_dir = Path("processed_data/Virat Kohli")
output_dir = Path("C:/Users/karsr/.gemini/antigravity-ide/brain/81c77b18-b859-4d5a-a7c6-6772023152d8/scratch")
output_dir.mkdir(parents=True, exist_ok=True)

for vid in videos:
    parquet_path = base_dir / vid / "smoothed_landmarks.parquet"
    if not parquet_path.exists():
        continue
        
    df = pd.read_parquet(parquet_path)
    
    if 'y_15' not in df.columns:
        continue
        
    hand_y = (df['y_15'] + df['y_16']) / 2.0
    hand_x = (df['x_15'] + df['x_16']) / 2.0
    
    fps = 30.0
    dt = 1.0 / fps
    
    vel_y = np.gradient(hand_y, dt)
    vel_x = np.gradient(hand_x, dt)
    vel_mag = np.sqrt(vel_x**2 + vel_y**2)
    
    frames = np.arange(len(df))
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color = 'tab:red'
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Hand Velocity (Motion Score)', color=color)
    ax1.plot(frames, vel_mag, color=color, marker='o', label='Velocity')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Hand Y Position (Inverted)', color=color)  
    ax2.plot(frames, hand_y, color=color, linestyle='--', marker='x', label='Hand Y')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.invert_yaxis() # Invert so higher on graph = higher physically
    
    plt.title(f"Motion Profile: {vid}")
    fig.tight_layout()  
    
    out_path = output_dir / f"{vid.replace(' ', '_')}_plot.png"
    plt.savefig(out_path)
    plt.close()
    
print("Plots generated in scratch directory.")
