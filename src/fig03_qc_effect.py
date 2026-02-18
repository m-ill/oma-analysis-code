# src_v2/fig03_qc_effect.py
"""
Fig.3: QC Effect (Revised per figure_plan5.md)
- Time history + PSD comparison
- Mode markers (0.2, 0.5, 0.77 Hz) on PSD
- Clear QC component description
"""
import numpy as np
import matplotlib.pyplot as plt
from src_v2.common import (
    load_inventory, get_representative_file, read_txt_file,
    demean, bandpass_filter, psd_welch, OUTPUT_DIR, MODE_FREQS
)

def main():
    df = load_inventory()
    
    sub = df[df["event"] == "chaba"]
    row = get_representative_file(sub, maximize=True)
    
    print(f"Using: {row['filename']}")
    
    t, x, y, fs = read_txt_file(row["path"])
    
    # Raw (demeaned)
    x_raw = demean(x)
    
    # QC: demean + bandpass (0.05-2 Hz)
    x_qc = bandpass_filter(x_raw, fs, 0.05, 2.0)
    
    # 60s snippet (middle)
    mid = len(t) // 2
    L = int(60 * fs)
    start, end = mid - L//2, mid + L//2
    t_snip = t[start:end] - t[start]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    
    # (a) Time - Raw
    axes[0, 0].plot(t_snip, x_raw[start:end], 'b-', linewidth=0.3)
    axes[0, 0].set_ylabel("Acceleration (X)")
    axes[0, 0].set_title("(a) Raw Signal (demeaned)")
    axes[0, 0].grid(True, alpha=0.3)
    
    # (b) Time - QC
    axes[0, 1].plot(t_snip, x_qc[start:end], 'r-', linewidth=0.3)
    axes[0, 1].set_ylabel("Acceleration (X)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_title("(b) After QC (detrend + BP 0.05-2 Hz)")
    axes[0, 1].grid(True, alpha=0.3)
    
    # Same y-limits
    ymax = max(np.abs(x_raw[start:end]).max(), np.abs(x_qc[start:end]).max()) * 1.1
    axes[0, 0].set_ylim(-ymax, ymax)
    axes[0, 1].set_ylim(-ymax, ymax)
    
    # (c) PSD - Raw
    f_raw, P_raw = psd_welch(x_raw, fs, nperseg=16384)
    mask = f_raw <= 2.0
    axes[1, 0].semilogy(f_raw[mask], P_raw[mask], 'b-', linewidth=1)
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("PSD")
    axes[1, 0].set_title("(c) PSD - Raw")
    axes[1, 0].grid(True, alpha=0.3, which='both')
    
    # Mode markers
    for fm in MODE_FREQS:
        axes[1, 0].axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    axes[1, 0].legend([f"Mode {i+1}: {f} Hz" for i, f in enumerate(MODE_FREQS)], 
                      fontsize=7, loc='upper right')
    
    # (d) PSD - QC
    f_qc, P_qc = psd_welch(x_qc, fs, nperseg=16384)
    mask = f_qc <= 2.0
    axes[1, 1].semilogy(f_qc[mask], P_qc[mask], 'r-', linewidth=1)
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("PSD")
    axes[1, 1].set_title("(d) PSD - After QC")
    axes[1, 1].grid(True, alpha=0.3, which='both')
    
    for fm in MODE_FREQS:
        axes[1, 1].axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    
    fig.suptitle(f"Fig.3: QC Effect — {row['filename']}\n(QC: detrend, anti-alias LPF, bandpass 0.05-2 Hz)", 
                 fontsize=11)
    fig.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig03_qc_effect.png", dpi=300, bbox_inches="tight")
    print("Saved Fig03_qc_effect.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
