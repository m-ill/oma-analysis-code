# src_v2/fig08_next_era.py
"""
Fig.8: NExT-ERA (Revised per figure_plan5.md)
- Raw vs Proposed correlation comparison
- ERA frequency clustering summary
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from src_v2.common import (
    load_inventory, get_representative_file, read_txt_file,
    demean, lowpass_filter, bandpass_filter, OUTPUT_DIR, MODE_FREQS
)
from src.next_era import next_era, compute_correlation

def main():
    df = load_inventory()
    
    sub = df[df["event"] == "chaba"]
    row = get_representative_file(sub, maximize=True)
    
    print(f"Using: {row['filename']}")
    
    t, x, y, fs = read_txt_file(row["path"])
    
    # Raw
    x_raw = demean(x)
    y_raw = demean(y)
    
    # Proposed
    x_prop = lowpass_filter(demean(x), fs, 10.0)
    y_prop = lowpass_filter(demean(y), fs, 10.0)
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
    
    print(f"Running NExT-ERA (fs={fs_ds:.1f} Hz)...")
    
    max_lag = 2000
    R_raw = compute_correlation(Y_raw, max_lag)
    R_prop = compute_correlation(Y_prop, max_lag)
    
    # ERA results
    results_raw = []
    results_prop = []
    for order in [10, 20, 30, 40]:
        freqs, damps, _ = next_era(Y_raw, fs_ds, order, max_lag=max_lag)
        for f, d in zip(freqs, damps):
            if 0.1 < f < 1.0:
                results_raw.append({'order': order, 'freq': f})
        
        freqs, damps, _ = next_era(Y_prop, fs_ds, order, max_lag=max_lag)
        for f, d in zip(freqs, damps):
            if 0.1 < f < 1.0:
                results_prop.append({'order': order, 'freq': f})
    
    print(f"Raw: {len(results_raw)} modes, Proposed: {len(results_prop)} modes")
    
    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    t_lag = np.arange(max_lag + 1) / fs_ds
    
    # Row 1: Correlation comparison
    # (a) Auto-correlation X
    ax = axes[0, 0]
    ax.plot(t_lag, R_raw[0, :] / R_raw[0, 0], 'b-', linewidth=0.5, alpha=0.5, label="Raw")
    ax.plot(t_lag, R_prop[0, :] / R_prop[0, 0], 'r-', linewidth=0.5, label="Proposed")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Normalized R_xx")
    ax.set_title("(a) Auto-correlation X")
    ax.set_xlim(0, 40)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # (b) Auto-correlation Y
    ax = axes[0, 1]
    ax.plot(t_lag, R_raw[1, :] / R_raw[1, 0], 'b-', linewidth=0.5, alpha=0.5, label="Raw")
    ax.plot(t_lag, R_prop[1, :] / R_prop[1, 0], 'r-', linewidth=0.5, label="Proposed")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Normalized R_yy")
    ax.set_title("(b) Auto-correlation Y")
    ax.set_xlim(0, 40)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # (c) Cross-correlation
    ax = axes[0, 2]
    Rxy_raw = np.array([np.sum(x_raw_ds[lag:] * y_raw_ds[:-lag]) / (len(x_raw_ds) - lag) if lag > 0 
                        else np.sum(x_raw_ds * y_raw_ds) / len(x_raw_ds) for lag in range(max_lag + 1)])
    Rxy_prop = np.array([np.sum(x_prop_ds[lag:] * y_prop_ds[:-lag]) / (len(x_prop_ds) - lag) if lag > 0 
                         else np.sum(x_prop_ds * y_prop_ds) / len(x_prop_ds) for lag in range(max_lag + 1)])
    
    ax.plot(t_lag, Rxy_raw / (np.abs(Rxy_raw).max() + 1e-10), 'b-', linewidth=0.5, alpha=0.5, label="Raw")
    ax.plot(t_lag, Rxy_prop / (np.abs(Rxy_prop).max() + 1e-10), 'r-', linewidth=0.5, label="Proposed")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Normalized R_xy")
    ax.set_title("(c) Cross-correlation")
    ax.set_xlim(0, 40)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Row 2: ERA frequencies
    # (d) Raw ERA
    ax = axes[1, 0]
    if results_raw:
        for res in results_raw:
            ax.scatter(res['freq'], res['order'], c='blue', s=40, alpha=0.6)
    for fm in MODE_FREQS:
        ax.axvline(fm, color='green', linestyle='--', alpha=0.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Model Order")
    ax.set_title("(d) ERA Frequencies - Raw")
    ax.set_xlim(0.1, 1.0)
    ax.grid(True, alpha=0.3)
    
    # (e) Proposed ERA
    ax = axes[1, 1]
    if results_prop:
        for res in results_prop:
            ax.scatter(res['freq'], res['order'], c='red', s=40, alpha=0.6)
    for fm in MODE_FREQS:
        ax.axvline(fm, color='green', linestyle='--', alpha=0.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Model Order")
    ax.set_title("(e) ERA Frequencies - Proposed")
    ax.set_xlim(0.1, 1.0)
    ax.grid(True, alpha=0.3)
    
    # (f) Combined histogram
    ax = axes[1, 2]
    if results_raw:
        ax.hist([r['freq'] for r in results_raw], bins=20, alpha=0.5, label="Raw", color='blue')
    if results_prop:
        ax.hist([r['freq'] for r in results_prop], bins=20, alpha=0.5, label="Proposed", color='red')
    for fm in MODE_FREQS:
        ax.axvline(fm, color='green', linestyle='--', alpha=0.7, linewidth=2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Count")
    ax.set_title("(f) Frequency Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.suptitle("Fig.8: NExT-ERA — Raw vs Proposed Preprocessing Comparison", fontsize=11, fontweight='bold')
    fig.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig08_next_era.png", dpi=300, bbox_inches="tight")
    print("Saved Fig08_next_era.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
