# src_v2/fig02_inventory.py
"""
Fig.2: Data Inventory and Axis Mapping Evidence
(a) Per-event file continuity (2h window)
(b) Axis mapping evidence via 0.1-0.3 Hz peak comparison
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from src_v2.common import (
    load_inventory, get_best_window, read_txt_file, demean,
    psd_welch, OUTPUT_DIR, F1_X_REF, F1_Y_REF
)

def plot_inventory():
    """Plot file availability per event."""
    df = load_inventory()
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=False)
    
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient (130831)", "Typhoon Chaba (161004)", "Typhoon Danas (131017)"]
    
    for ax, event, title in zip(axes, events, titles):
        sub = df[df["event"] == event].sort_values("dt_start")
        win = get_best_window(sub, n_files=12, maximize=(event != "ambient"))
        
        for _, row in win.iterrows():
            t0 = row["dt_start"]
            t1 = t0 + pd.Timedelta(minutes=10)
            ax.barh(0, (t1-t0).total_seconds()/3600, left=mdates.date2num(t0), 
                   height=0.5, color='blue' if event == 'ambient' else 'red', alpha=0.7)
        
        ax.set_title(f"{title} — 2h Window ({len(win)} files)", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_yticks([])
        ax.set_xlim(mdates.date2num(win["dt_start"].min()), 
                   mdates.date2num(win["dt_start"].max() + pd.Timedelta(minutes=15)))
    
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig02a_inventory.png", dpi=300, bbox_inches="tight")
    print("Saved Fig02a_inventory.png")
    plt.close(fig)

def plot_axis_mapping():
    """Plot axis mapping evidence via PSD peaks."""
    df = load_inventory()
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient", "Chaba", "Danas"]
    
    for ax, event, title in zip(axes, events, titles):
        sub = df[df["event"] == event].sort_values("dt_start")
        row = sub.iloc[len(sub)//2]  # Middle file
        
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x)
        y = demean(y)
        
        f, Pxx = psd_welch(x, fs, nperseg=min(len(x), 16384))
        _, Pyy = psd_welch(y, fs, nperseg=min(len(y), 16384))
        
        mask = (f >= 0.1) & (f <= 0.3)
        ax.semilogy(f[mask], Pxx[mask], 'b-', linewidth=1.5, label="Ch1")
        ax.semilogy(f[mask], Pyy[mask], 'r-', linewidth=1.5, label="Ch2")
        
        ax.axvline(F1_X_REF, color='blue', linestyle='--', alpha=0.5, label=f"f1_X={F1_X_REF}")
        ax.axvline(F1_Y_REF, color='red', linestyle='--', alpha=0.5, label=f"f1_Y={F1_Y_REF}")
        
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(title, fontweight='bold')
        ax.set_xlim(0.1, 0.3)
        ax.grid(True, alpha=0.3, which='both')
        
        if event == "ambient":
            ax.set_ylabel("PSD")
            ax.legend(fontsize=7, loc='upper right')
    
    fig.suptitle("Fig.2b: Axis Mapping Evidence (0.1–0.3 Hz)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Fig02b_axis_mapping.png", dpi=300, bbox_inches="tight")
    print("Saved Fig02b_axis_mapping.png")
    plt.close(fig)

def main():
    plot_inventory()
    plot_axis_mapping()

if __name__ == "__main__":
    main()
