# src_v2/fig05_time_history.py
"""
Fig.5: Time History Comparison (Ambient vs Typhoons)
"""
import numpy as np
import matplotlib.pyplot as plt
from src_v2.common import (
    load_inventory, get_representative_file, read_txt_file,
    demean, lowpass_filter, OUTPUT_DIR
)

def main():
    df = load_inventory()
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient (130831)", "Typhoon Chaba (161004)", "Typhoon Danas (131017)"]
    colors = ["blue", "red", "orange"]
    
    for ax, event, title, color in zip(axes, events, titles, colors):
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x)
        x = lowpass_filter(x, fs, 10.0)
        
        # Downsample for plotting
        step = int(fs / 100)
        t_plot = t[::step]
        x_plot = x[::step]
        
        ax.plot(t_plot, x_plot, color=color, linewidth=0.3)
        ax.set_ylabel(f"Accel (X)")
        ax.set_title(f"{title}: {row['filename']}", fontsize=10)
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Fig.5: Representative Time History (LPF 10 Hz)", fontsize=11)
    fig.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig05_time_history.png", dpi=300, bbox_inches="tight")
    print("Saved Fig05_time_history.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
