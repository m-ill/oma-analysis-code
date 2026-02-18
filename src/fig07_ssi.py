# src_v2/fig07_ssi.py
"""
Fig.7: SSI Stabilization (Revised per figure_plan5.md)
- (a) Raw stabilization diagram
- (b) Proposed (preprocessed) stabilization diagram
- Summary statistics comparison
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from src_v2.common import (
    load_inventory, get_representative_file, read_txt_file,
    demean, lowpass_filter, bandpass_filter, psd_welch, 
    OUTPUT_DIR, F1_X_REF, F1_Y_REF, MODE_FREQS
)
from src.ssi_cov import stabilization_diagram_data

def run_ssi(Y, fs, label=""):
    """Run SSI and return poles with stats."""
    orders = list(range(4, 60, 2))
    poles = stabilization_diagram_data(Y, fs, orders)
    
    # Count stable poles near each mode
    stats = {}
    for i, fm in enumerate(MODE_FREQS):
        stable_near = sum(1 for p in poles if p['stable'] and abs(p['freq'] - fm) < 0.02)
        stats[f"stable_mode{i+1}"] = stable_near
    
    stats["total_stable"] = sum(1 for p in poles if p['stable'])
    stats["total_poles"] = len(poles)
    stats["stable_ratio"] = stats["total_stable"] / max(1, stats["total_poles"])
    
    print(f"{label}: {stats}")
    return poles, stats

def plot_stab_diagram(ax, poles, title, max_freq=2.0):
    """Plot stabilization diagram on given axis."""
    for pole in poles:
        if pole['freq'] > max_freq:
            continue
        if pole['stable']:
            marker, color, size = 's', 'green', 15
        elif pole['stable_freq']:
            marker, color, size = 'o', 'blue', 10
        else:
            marker, color, size = 'x', 'red', 8
        ax.scatter(pole['freq'], pole['order'], marker=marker, c=color, s=size, alpha=0.6)
    
    for fm in MODE_FREQS:
        ax.axvline(fm, color='green', linestyle='--', alpha=0.3, linewidth=1.5)
    
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Model Order")
    ax.set_title(title)
    ax.set_xlim(0, max_freq)
    ax.grid(True, alpha=0.3)

def main():
    df = load_inventory()
    
    sub = df[df["event"] == "chaba"]
    row = get_representative_file(sub, maximize=True)
    
    print(f"Using: {row['filename']}")
    
    t, x, y, fs = read_txt_file(row["path"])
    
    # Raw: just demean
    x_raw = demean(x)
    y_raw = demean(y)
    
    # Proposed: demean + LPF + bandpass
    x_prop = demean(x)
    y_prop = demean(y)
    x_prop = lowpass_filter(x_prop, fs, 10.0)
    y_prop = lowpass_filter(y_prop, fs, 10.0)
    x_prop = bandpass_filter(x_prop, fs, 0.05, 2.0)
    y_prop = bandpass_filter(y_prop, fs, 0.05, 2.0)
    
    # Downsample
    factor = int(fs / 50)
    x_raw_ds = signal.decimate(x_raw, factor)
    y_raw_ds = signal.decimate(y_raw, factor)
    x_prop_ds = signal.decimate(x_prop, factor)
    y_prop_ds = signal.decimate(y_prop, factor)
    fs_ds = fs / factor
    
    Y_raw = np.vstack([x_raw_ds, y_raw_ds])
    Y_prop = np.vstack([x_prop_ds, y_prop_ds])
    
    print(f"Running SSI-COV (fs={fs_ds:.1f} Hz)...")
    
    poles_raw, stats_raw = run_ssi(Y_raw, fs_ds, "Raw")
    poles_prop, stats_prop = run_ssi(Y_prop, fs_ds, "Proposed")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    plot_stab_diagram(axes[0], poles_raw, "(a) Raw (demean only)")
    plot_stab_diagram(axes[1], poles_prop, "(b) Proposed (QC + BP)")
    
    # Add stats text
    axes[0].text(0.02, 0.98, 
                 f"Stable: {stats_raw['total_stable']}/{stats_raw['total_poles']} ({stats_raw['stable_ratio']:.1%})",
                 transform=axes[0].transAxes, fontsize=9, va='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[1].text(0.02, 0.98,
                 f"Stable: {stats_prop['total_stable']}/{stats_prop['total_poles']} ({stats_prop['stable_ratio']:.1%})",
                 transform=axes[1].transAxes, fontsize=9, va='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    fig.suptitle("Fig.7: SSI-COV Stabilization — Raw vs Proposed Preprocessing\n(■ stable, ○ freq-stable, × unstable)", 
                 fontsize=11)
    fig.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig07_ssi.png", dpi=300, bbox_inches="tight")
    print("Saved Fig07_ssi.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
