import json
import pandas as pd
import numpy as np
from pathlib import Path

def build_benchmarks(processed_dir: Path):
    print("PHASE 1: PROCESS ALL ACCEPTED VIDEOS")
    data = []
    
    for player_dir in processed_dir.iterdir():
        if not player_dir.is_dir():
            continue
            
        for video_dir in player_dir.iterdir():
            if not video_dir.is_dir():
                continue
                
            metrics_file = video_dir / "metrics.json"
            tracking_file = video_dir / "tracking_metrics.json"
            meta_file = video_dir / "video_metadata.json"
            
            if not metrics_file.exists():
                continue
                
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
                
            if "error" in metrics:
                continue
                
            tracking_quality = np.nan
            if tracking_file.exists():
                with open(tracking_file, "r") as f:
                    trk = json.load(f)
                    tracking_quality = trk.get("head_tracking_quality", np.nan)
                    
            total_frames = np.nan
            if meta_file.exists():
                with open(meta_file, "r") as f:
                    meta = json.load(f)
                    total_frames = meta.get("frame_count", np.nan)
                    
            data.append({
                "player": player_dir.name,
                "video_name": video_dir.name,
                "head_stability": metrics.get("head_stability_swing", np.nan),
                "max_hand_speed": metrics.get("max_hand_speed_swing", np.nan),
                "spine_lean": metrics.get("spine_lean_deg", np.nan),
                "base_width": metrics.get("base_width", np.nan),
                "tracking_quality": tracking_quality,
                "swing_frames": metrics.get("swing_frames", ""),
                "total_frames": total_frames
            })
            
    df = pd.DataFrame(data).dropna(subset=["head_stability"])
    df.to_csv("elite_metrics.csv", index=False)
    print(f"Generated elite_metrics.csv with {len(df)} videos.")
    
    print("\nPHASE 2: PLAYER-LEVEL STATISTICS")
    metrics_list = ["head_stability", "max_hand_speed", "spine_lean", "base_width"]
    player_stats = df.groupby("player")[metrics_list].agg(['mean', 'median', 'std', 'min', 'max'])
    player_stats.to_csv("player_benchmarks.csv")
    print("Generated player_benchmarks.csv")
    
    print("\nPHASE 3: GLOBAL ELITE BENCHMARK")
    global_benchmark = {}
    for m in metrics_list:
        global_benchmark[m] = {
            "mean": float(df[m].mean()),
            "median": float(df[m].median()),
            "std": float(df[m].std()),
            "min": float(df[m].min()),
            "max": float(df[m].max())
        }
    with open("elite_benchmark.json", "w") as f:
        json.dump(global_benchmark, f, indent=4)
    print("Generated elite_benchmark.json")
    
    print("\nPHASE 4: PERCENTILE ANALYSIS")
    percentiles = {}
    for m in metrics_list:
        percentiles[m] = {
            "p10": float(df[m].quantile(0.10)),
            "p25": float(df[m].quantile(0.25)),
            "p50": float(df[m].quantile(0.50)),
            "p75": float(df[m].quantile(0.75)),
            "p90": float(df[m].quantile(0.90))
        }
    with open("elite_percentiles.json", "w") as f:
        json.dump(percentiles, f, indent=4)
    print("Generated elite_percentiles.json")
    
    print("\nPHASE 5: COACHING BANDS")
    bands = {}
    
    # Head Stability (Lower is better)
    p = percentiles["head_stability"]
    bands["head_stability"] = {
        "Elite": f"{global_benchmark['head_stability']['min']:.4f} - {p['p25']:.4f}",
        "Good": f"{p['p25']:.4f} - {p['p50']:.4f}",
        "Average": f"{p['p50']:.4f} - {p['p75']:.4f}",
        "Needs Improvement": f"Above {p['p75']:.4f}"
    }
    
    # Max Hand Speed & Base Width (Higher is better)
    for m in ["max_hand_speed", "base_width"]:
        p = percentiles[m]
        bands[m] = {
            "Needs Improvement": f"Below {p['p25']:.4f}",
            "Average": f"{p['p25']:.4f} - {p['p50']:.4f}",
            "Good": f"{p['p50']:.4f} - {p['p75']:.4f}",
            "Elite": f"Above {p['p75']:.4f}"
        }
        
    # Spine Lean (Target around median)
    p = percentiles["spine_lean"]
    bands["spine_lean"] = {
        "Elite": f"{p['p25']:.1f}° - {p['p75']:.1f}°",
        "Good": f"({p['p10']:.1f}° - {p['p25']:.1f}°) OR ({p['p75']:.1f}° - {p['p90']:.1f}°)",
        "Needs Improvement": f"Below {p['p10']:.1f}° OR Above {p['p90']:.1f}°"
    }
    
    with open("coaching_bands.json", "w") as f:
        json.dump(bands, f, indent=4)
    print("Generated coaching_bands.json")
    
    print("\nPHASE 6: BENCHMARK REPORT")
    # Generate the Markdown report dynamically based on the dataset
    md = "# 🏏 Elite Benchmark Report\n\n"
    
    md += "## Total Processing Summary\n"
    md += f"- **Accepted Videos:** {len(df)}\n"
    # Find total folders
    total = sum(1 for p in processed_dir.iterdir() if p.is_dir() for v in p.iterdir() if v.is_dir())
    md += f"- **Total Videos:** {total}\n"
    md += f"- **Rejected Videos:** {total - len(df)}\n\n"
    
    md += "## Player Summaries\n"
    counts = df['player'].value_counts()
    for player, count in counts.items():
        md += f"- **{player}**: {count} clips\n"
    
    md += "\n## Global Benchmarks\n"
    for m in metrics_list:
        md += f"### {m.replace('_', ' ').title()}\n"
        md += f"- **Mean:** {global_benchmark[m]['mean']:.4f}\n"
        md += f"- **Median (Elite Target):** {global_benchmark[m]['median']:.4f}\n"
        md += f"- **Std Dev:** {global_benchmark[m]['std']:.4f}\n"
        md += f"- **Min:** {global_benchmark[m]['min']:.4f}\n"
        md += f"- **Max:** {global_benchmark[m]['max']:.4f}\n\n"
        
        # Outliers
        if m == "head_stability":
            top_outliers = df.nlargest(5, m)[['player', 'video_name', m]]
        else:
            top_outliers = df.nsmallest(5, m)[['player', 'video_name', m]]
            
        md += "**Top 5 Outliers (Needs Manual Review):**\n"
        md += top_outliers.to_markdown(index=False) + "\n\n"
        
    with open("benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(md)
        
    print("Generated benchmark_report.md")
    print("\n✅ ELITE BENCHMARK DATABASE COMPLETE!")

if __name__ == "__main__":
    build_benchmarks(Path("processed_data"))
