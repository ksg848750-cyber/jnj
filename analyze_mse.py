import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

def analyze_mse(video_out_dir: Path):
    parquet_file = video_out_dir / "smoothed_landmarks.parquet"
    phase_file = video_out_dir / "phase_segments.json"
    
    df = pd.read_parquet(parquet_file)
    with open(phase_file, "r") as f:
        phases = json.load(f)
        
    swing_start = phases["swing"]["start_frame"]
    swing_end = phases["swing"]["end_frame"]
    
    # Extract Swing phase data
    head_x = df.loc[swing_start:swing_end, 'head_center_x'].values
    head_y = df.loc[swing_start:swing_end, 'head_center_y'].values
    
    t = np.arange(len(head_x))
    px = np.polyfit(t, head_x, 1)
    py = np.polyfit(t, head_y, 1)
    
    fit_x = np.polyval(px, t)
    fit_y = np.polyval(py, t)
    
    err_x = (head_x - fit_x)**2
    err_y = (head_y - fit_y)**2
    total_err = err_x + err_y
    
    # Plot X and Y against their linear fits
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    frames = range(swing_start, swing_end + 1)
    plt.plot(frames, head_x, 'o-', label='Head X', color='blue')
    plt.plot(frames, fit_x, '--', label='Linear Fit X', color='cyan')
    plt.plot(frames, head_y, 'o-', label='Head Y', color='red')
    plt.plot(frames, fit_y, '--', label='Linear Fit Y', color='orange')
    plt.title(f'Head Movement vs Linear Fit ({video_out_dir.name})')
    plt.legend()
    plt.grid()
    
    plt.subplot(2, 1, 2)
    plt.bar(frames, total_err, color='purple', alpha=0.7)
    plt.title('Squared Error per Frame')
    plt.xlabel('Frame')
    plt.ylabel('Squared Error')
    plt.grid()
    
    plt.tight_layout()
    out_file = video_out_dir / "mse_analysis.png"
    plt.savefig(out_file)
    print(f"Saved MSE analysis to {out_file}")

if __name__ == "__main__":
    analyze_mse(Path('processed_data/joe root/WhatsApp Video 2026-06-05 at 12.02.39 AM'))
