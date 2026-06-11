import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_vel():
    df = pd.read_parquet('processed_data/joe root/WhatsApp Video 2026-06-05 at 12.02.39 AM/smoothed_landmarks.parquet')
    hand_y = (df['y_15'] + df['y_16']) / 2.0
    hand_x = (df['x_15'] + df['x_16']) / 2.0
    dt = 1.0/30.0
    
    hand_y_vel = np.gradient(hand_y, dt)
    hand_x_vel = np.gradient(hand_x, dt)
    vel = np.sqrt(hand_x_vel**2 + hand_y_vel**2)
    
    frames = np.arange(len(vel))
    
    plt.figure(figsize=(10, 5))
    plt.plot(frames, vel, 'g-', label='Hand Velocity Magnitude', linewidth=2)
    plt.axvline(x=4, color='orange', linestyle='--', label='Backlift Peak')
    
    plt.title('Hand Velocity over Time (Joe Root 12.02.39 AM)')
    plt.xlabel('Frame')
    plt.ylabel('Velocity')
    plt.legend()
    plt.grid()
    
    out = Path('C:/Users/karsr/.gemini/antigravity-ide/brain/81c77b18-b859-4d5a-a7c6-6772023152d8/hand_vel_analysis.png')
    plt.savefig(out)
    print(f"Saved {out}")

if __name__ == '__main__':
    plot_vel()
