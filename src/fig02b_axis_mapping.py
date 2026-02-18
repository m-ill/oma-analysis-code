# src_v2/fig02b_axis_mapping.py
"""
Fig.2b: Axis Mapping Evidence (Revised per figure_plan5.md)
- Normalized PSD per channel
- Peak detection with markers
- Clear mapping conclusion
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from src_v2.common import (
    load_inventory, read_txt_file, demean, psd_welch,
    OUTPUT_DIR, F1_X_REF, F1_Y_REF, MODE_FREQS
)

def find_peak_in_band(f, P, fmin, fmax):
    """Find peak frequency and value in band."""
    mask = (f >= fmin) & (f <= fmax)
    if not mask.any():
        return np.nan, np.nan
    idx = np.argmax(P[mask])
    return f[mask][idx], P[mask][idx]

def main():
    df = load_inventory()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    events = ["ambient", "chaba", "danas"]
    titles = ["Ambient", "Typhoon Chaba", "Typhoon Danas"]
    
    mapping_results = []
    
    for ax, event, title in zip(axes, events, titles):
        sub = df[df["event"] == event].sort_values("dt_start")
        if sub.empty:
            continue
        
        row = sub.iloc[len(sub)//2]  # Middle file
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x)
        y = demean(y)
        
        # High-resolution PSD
        f, Pxx = psd_welch(x, fs, nperseg=min(len(x), 32768))
        _, Pyy = psd_welch(y, fs, nperseg=min(len(y), 32768))
        
        # Focus on 0.05-1.0 Hz
        mask = (f >= 0.05) & (f <= 1.0)
        f_plot = f[mask]
        
        # Normalize each channel to its max
        Pxx_norm = Pxx[mask] / np.max(Pxx[mask])
        Pyy_norm = Pyy[mask] / np.max(Pyy[mask])
        
        ax.plot(f_plot, Pxx_norm, 'b-', linewidth=1.5, label="Ch1")
        ax.plot(f_plot, Pyy_norm, 'r-', linewidth=1.5, label="Ch2")
        
        # Find peaks in 1st mode band (0.15-0.25 Hz)
        f1_ch1, _ = find_peak_in_band(f, Pxx, 0.15, 0.25)
        f1_ch2, _ = find_peak_in_band(f, Pyy, 0.15, 0.25)
        
        # Mark peaks
        if not np.isnan(f1_ch1):
            ax.axvline(f1_ch1, color='blue', linestyle=':', alpha=0.7, linewidth=2)
            ax.text(f1_ch1, 1.05, f'{f1_ch1:.3f}', ha='center', fontsize=8, color='blue')
        if not np.isnan(f1_ch2):
            ax.axvline(f1_ch2, color='red', linestyle=':', alpha=0.7, linewidth=2)
            ax.text(f1_ch2, 0.95, f'{f1_ch2:.3f}', ha='center', fontsize=8, color='red')
        
        # Reference lines
        ax.axvline(F1_X_REF, color='blue', linestyle='--', alpha=0.3, label=f"f1_X ref={F1_X_REF}")
        ax.axvline(F1_Y_REF, color='red', linestyle='--', alpha=0.3, label=f"f1_Y ref={F1_Y_REF}")
        
        # Determine mapping
        d1x = abs(f1_ch1 - F1_X_REF) if not np.isnan(f1_ch1) else 1
        d1y = abs(f1_ch1 - F1_Y_REF) if not np.isnan(f1_ch1) else 1
        d2x = abs(f1_ch2 - F1_X_REF) if not np.isnan(f1_ch2) else 1
        d2y = abs(f1_ch2 - F1_Y_REF) if not np.isnan(f1_ch2) else 1
        
        if d1x + d2y < d1y + d2x:
            mapping = "Ch1=X, Ch2=Y"
            swap = False
        else:
            mapping = "Ch1=Y, Ch2=X (SWAP)"
            swap = True
        
        mapping_results.append((event, mapping, swap))
        
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(f"{title}\n{mapping}", fontweight='bold', fontsize=10)
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(0, 1.2)
        ax.grid(True, alpha=0.3)
        
        if event == "ambient":
            ax.set_ylabel("Normalized PSD")
            ax.legend(fontsize=7, loc='upper right')
    
    fig.suptitle("Fig.2b: Axis Mapping Evidence — Peak-based Channel Identification", fontsize=11)
    fig.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig02b_axis_mapping.png", dpi=300, bbox_inches="tight")
    print("Saved Fig02b_axis_mapping.png")
    print("Mapping results:", mapping_results)
    plt.close(fig)

if __name__ == "__main__":
    main()
