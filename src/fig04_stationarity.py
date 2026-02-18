# src_v2/fig04_stationarity.py
"""
Fig.4: Stationarity Score & Selection (Revised per figure_plan5.md)
- x-axis as time instead of index
- RMS overlay to show "big but non-stationary" condition
- Clear threshold rule
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm
from src_v2.common import (
    load_inventory, get_best_window, read_txt_file, demean,
    stationarity_score, rms_bandlimited, OUTPUT_DIR
)

def main():
    df = load_inventory()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex='col')
    
    events = ["chaba", "danas"]
    titles = ["Typhoon Chaba", "Typhoon Danas"]
    
    for col, (event, title) in enumerate(zip(events, titles)):
        sub = df[df["event"] == event]
        win = get_best_window(sub, n_files=12, maximize=True)
        
        times = []
        scores = []
        rms_list = []
        
        for _, row in tqdm(win.iterrows(), total=len(win), desc=event):
            times.append(row["dt_start"])
            t, x, y, fs = read_txt_file(row["path"])
            x = demean(x)
            scores.append(stationarity_score(x, fs))
            rms_list.append(rms_bandlimited(x, fs, 0.05, 0.5))
        
        times = pd.to_datetime(times)
        scores = np.array(scores)
        rms = np.array(rms_list)
        
        threshold = np.median(scores)
        selected = scores <= threshold
        
        # (a) Stationarity Score
        ax = axes[0, col]
        ax.bar(times[~selected], scores[~selected], width=0.006, color='gray', alpha=0.5, label="Non-selected")
        ax.bar(times[selected], scores[selected], width=0.006, color='blue', alpha=0.8, label="Selected")
        ax.axhline(threshold, color='red', linestyle='--', linewidth=2, label=f"Threshold (median)={threshold:.3f}")
        ax.set_ylabel("Stationarity Score\n(lower = better)")
        ax.set_title(f"{title}\n(a) Stationarity Score")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        
        # (b) RMS overlay
        ax = axes[1, col]
        ax.bar(times, rms, width=0.006, color='orange', alpha=0.7)
        # Highlight selected
        ax.bar(times[selected], rms[selected], width=0.006, color='blue', alpha=0.8)
        ax.set_ylabel("RMS (0.05-0.5 Hz)")
        ax.set_xlabel("Segment Start Time")
        ax.set_title("(b) Response Intensity (blue=selected)")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    
    fig.suptitle("Fig.4: Stationarity Score & Segment Selection\n(Selection rule: lowest 50% by stationarity score)", 
                 fontsize=11)
    fig.tight_layout()
    fig.autofmt_xdate()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig04_stationarity.png", dpi=300, bbox_inches="tight")
    print("Saved Fig04_stationarity.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
