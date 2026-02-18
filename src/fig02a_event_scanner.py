# src_v2/fig02a_event_scanner.py
"""
Fig.2a: Event Scanner (Redesigned per figure_plan5.md)
- (a) Response Intensity Scan: Low-frequency RMS vs time with 2h selection
- (b) Stationarity Score Scan: Score vs time with threshold and selection
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from tqdm import tqdm
from src_v2.common import (
    load_inventory, get_best_window, read_txt_file, demean,
    rms_bandlimited, stationarity_score, OUTPUT_DIR
)

def main():
    df = load_inventory()
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex='col')
    
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient (130831)", "Typhoon Chaba (161004)", "Typhoon Danas (131017)"]
    colors = {"ambient": "blue", "chaba": "red", "danas": "orange"}
    
    for col, (event, title) in enumerate(zip(["chaba", "danas"], 
                                              ["Typhoon Chaba (161004)", "Typhoon Danas (131017)"])):
        sub = df[df["event"] == event].sort_values("dt_start").reset_index(drop=True)
        if sub.empty:
            continue
        
        # Get best 2h window
        win = get_best_window(sub, n_files=12, maximize=True)
        win_start = win["dt_start"].min()
        win_end = win["dt_start"].max()
        
        # Compute RMS and stationarity for all files
        times = []
        rms_x_list = []
        rms_y_list = []
        stat_list = []
        
        for _, row in tqdm(sub.iterrows(), total=len(sub), desc=f"{event}"):
            times.append(row["dt_start"])
            try:
                t, x, y, fs = read_txt_file(row["path"], max_rows=60000)  # First 60s for speed
                x = demean(x)
                y = demean(y)
                rms_x = rms_bandlimited(x, fs, 0.05, 0.5)
                rms_y = rms_bandlimited(y, fs, 0.05, 0.5)
                stat = stationarity_score(x, fs)
            except:
                rms_x = rms_y = stat = np.nan
            rms_x_list.append(rms_x)
            rms_y_list.append(rms_y)
            stat_list.append(stat)
        
        times = pd.to_datetime(times)
        rms_x = np.array(rms_x_list)
        rms_y = np.array(rms_y_list)
        rms_max = np.maximum(rms_x, rms_y)
        stat = np.array(stat_list)
        
        # (a) Response Intensity Scan
        ax = axes[0, col]
        ax.semilogy(times, rms_max, 'o-', color=colors[event], markersize=3, linewidth=1)
        ax.axvspan(win_start, win_end + pd.Timedelta(minutes=10), 
                   alpha=0.3, color='green', label="Selected 2h")
        ax.set_ylabel("RMS (0.05-0.5 Hz)")
        ax.set_title(f"{title}\n(a) Response Intensity")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        
        # (b) Stationarity Score Scan
        ax = axes[1, col]
        ax.plot(times, stat, 'o-', color='gray', markersize=3, linewidth=1)
        
        # Mark selected segments
        selected_times = win["dt_start"].values
        selected_mask = np.isin(times, selected_times)
        ax.scatter(times[selected_mask], stat[selected_mask], 
                  c='blue', s=50, marker='s', label="Selected", zorder=5)
        
        threshold = np.nanmedian(stat)
        ax.axhline(threshold, color='red', linestyle='--', label=f"Threshold={threshold:.3f}")
        ax.set_ylabel("Stationarity Score")
        ax.set_title("(b) Stationarity Scan")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        
        # (c) Combined view with color-coded bars
        ax = axes[2, col]
        for i, (t, rms, s) in enumerate(zip(times, rms_max, stat)):
            color = 'green' if t in selected_times.astype('datetime64[ns]') else 'lightgray'
            ax.bar(mdates.date2num(t), rms, width=0.005, color=color, edgecolor='black', linewidth=0.3)
        
        ax.set_ylabel("RMS (0.05-0.5 Hz)")
        ax.set_xlabel("Time")
        ax.set_title("(c) File-level Intensity (green=selected)")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    
    fig.suptitle("Fig.2a: Event Scanner — Typhoon Detection & Segment Selection", fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.autofmt_xdate()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig02a_event_scanner.png", dpi=300, bbox_inches="tight")
    print("Saved Fig02a_event_scanner.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
