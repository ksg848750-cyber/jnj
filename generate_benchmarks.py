import json
from pathlib import Path
import pandas as pd
import numpy as np

def generate_benchmarks(processed_dir: Path):
    data = []
    
    for player_dir in processed_dir.iterdir():
        if not player_dir.is_dir():
            continue
            
        for video_dir in player_dir.iterdir():
            if not video_dir.is_dir():
                continue
                
            metrics_file = video_dir / "metrics.json"
            if not metrics_file.exists():
                continue
                
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
                
            # Filter out videos with failed extraction
            if "error" in metrics:
                continue
                
            data.append({
                "player": player_dir.name,
                "video": video_dir.name,
                "head_stability": metrics.get("head_stability_swing", np.nan),
                "max_hand_speed": metrics.get("max_hand_speed_swing", np.nan),
                "base_width": metrics.get("base_width", np.nan),
                "spine_lean": metrics.get("spine_lean_deg", np.nan)
            })
            
    df = pd.DataFrame(data).dropna()
    print(f"Loaded {len(df)} successful videos.")
    
    # Calculate Benchmarks
    metrics = ["head_stability", "max_hand_speed", "base_width", "spine_lean"]
    
    benchmarks = {}
    for m in metrics:
        benchmarks[m] = {
            "mean": float(df[m].mean()),
            "median": float(df[m].median()),
            "std": float(df[m].std()),
            "min": float(df[m].min()),
            "max": float(df[m].max()),
            "p25": float(df[m].quantile(0.25)),
            "p75": float(df[m].quantile(0.75))
        }
        
    # Print formatted report
    print("\n================ ELITE PLAYER BENCHMARKS ================")
    for m in metrics:
        print(f"\nMetric: {m.replace('_', ' ').title()}")
        print(f"  Target Range (25th - 75th): {benchmarks[m]['p25']:.4f} to {benchmarks[m]['p75']:.4f}")
        print(f"  Median (Gold Standard): {benchmarks[m]['median']:.4f}")
        print(f"  Extreme Limits: Min: {benchmarks[m]['min']:.4f} | Max: {benchmarks[m]['max']:.4f}")
        
    out_file = Path("elite_benchmarks.json")
    with open(out_file, "w") as f:
        json.dump(benchmarks, f, indent=4)
        
    print(f"\nBenchmarks saved to {out_file}")

if __name__ == "__main__":
    generate_benchmarks(Path("processed_data"))
