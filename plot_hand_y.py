import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_hand_y(player, video):
    parquet_path = Path(f"processed_data/{player}/{video}/smoothed_landmarks.parquet")
    df = pd.read_parquet(parquet_path)
    hand_y = (df['y_15'] + df['y_16']) / 2.0
    
    plt.figure()
    plt.plot(hand_y)
    plt.title(f"{player} - {video} Hand Y (Lower is Higher Physical Point)")
    plt.savefig(f"{player}_{video}_hand_y.png")
    plt.close()

plot_hand_y("joe root", "07")
plot_hand_y("Steve Smith", "87")
