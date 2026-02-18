# src_v2/fig06_spectral.py
"""
Fig.6: Spectral Analysis (Revised per figure_plan5.md)
- (a) PSD comparison with all 3 modes marked
- (b) FDD SV1 + SV2 in log/dB scale
- (c) Mode zoom insets
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from src_v2.common import (
    load_inventory, get_representative_file, read_txt_file,
    demean, psd_welch, OUTPUT_DIR, MODE_FREQS, F1_X_REF, F1_Y_REF
)

def fdd_sv(x, y, fs, nperseg=16384):
    """Compute SV1 and SV2 from 2-channel CSD."""
    nperseg = min(len(x), nperseg)
    f, Sxx = signal.csd(x, x, fs, window='hann', nperseg=nperseg, detrend='constant')
    _, Syy = signal.csd(y, y, fs, window='hann', nperseg=nperseg, detrend='constant')
    _, Sxy = signal.csd(x, y, fs, window='hann', nperseg=nperseg, detrend='constant')
    
    sv1 = np.zeros(len(f))
    sv2 = np.zeros(len(f))
    for i in range(len(f)):
        S = np.array([[Sxx[i], Sxy[i]], [np.conj(Sxy[i]), Syy[i]]])
        s = np.linalg.svd(S, compute_uv=False)
        sv1[i] = np.real(s[0])
        sv2[i] = np.real(s[1]) if len(s) > 1 else 0
    return f, sv1, sv2

def main():
    df = load_inventory()
    
    events = ["ambient", "chaba", "danas"]
    colors = {"ambient": "blue", "chaba": "red", "danas": "orange"}
    labels = {"ambient": "Ambient", "chaba": "Typhoon Chaba", "danas": "Typhoon Danas"}
    
    fig = plt.figure(figsize=(16, 10))
    
    # (a) PSD comparison - full width
    ax1 = fig.add_subplot(2, 2, 1)
    
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x = demean(x)
        f, Pxx = psd_welch(x, fs, nperseg=16384)
        mask = f <= 2.0
        ax1.semilogy(f[mask], Pxx[mask], color=colors[event], linewidth=1.5, label=labels[event])
    
    for fm in MODE_FREQS:
        ax1.axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("PSD (X-direction)")
    ax1.set_title("(a) PSD Comparison")
    ax1.legend()
    ax1.grid(True, alpha=0.3, which='both')
    ax1.set_xlim(0, 2)
    
    # (b) FDD SV1 + SV2 (log scale)
    ax2 = fig.add_subplot(2, 2, 2)
    
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x, y = demean(x), demean(y)
        f, sv1, sv2 = fdd_sv(x, y, fs, nperseg=16384)
        mask = f <= 2.0
        
        # Plot SV1 solid, SV2 dashed
        ax2.semilogy(f[mask], sv1[mask], color=colors[event], linewidth=1.5, label=f"{labels[event]} SV1")
        ax2.semilogy(f[mask], sv2[mask], color=colors[event], linewidth=1, linestyle='--', alpha=0.5)
    
    for fm in MODE_FREQS:
        ax2.axvline(fm, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
    
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Singular Value (log)")
    ax2.set_title("(b) FDD SV1 (solid) + SV2 (dashed)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.set_xlim(0, 2)
    
    # (c) Mode 1 zoom (0.15-0.25 Hz)
    ax3 = fig.add_subplot(2, 3, 4)
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x, y = demean(x), demean(y)
        f, sv1, sv2 = fdd_sv(x, y, fs, nperseg=16384)
        mask = (f >= 0.15) & (f <= 0.25)
        ax3.plot(f[mask], sv1[mask], color=colors[event], linewidth=2)
    
    ax3.axvline(F1_X_REF, color='blue', linestyle='--', alpha=0.5)
    ax3.axvline(F1_Y_REF, color='red', linestyle='--', alpha=0.5)
    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("SV1")
    ax3.set_title("(c) Mode 1 Zoom (0.15-0.25 Hz)")
    ax3.grid(True, alpha=0.3)
    
    # (d) Mode 2 zoom (0.45-0.60 Hz)
    ax4 = fig.add_subplot(2, 3, 5)
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x, y = demean(x), demean(y)
        f, sv1, sv2 = fdd_sv(x, y, fs, nperseg=16384)
        mask = (f >= 0.45) & (f <= 0.60)
        ax4.plot(f[mask], sv1[mask], color=colors[event], linewidth=2)
    
    ax4.axvline(0.52, color='green', linestyle='--', alpha=0.5)
    ax4.set_xlabel("Frequency (Hz)")
    ax4.set_title("(d) Mode 2 Zoom (0.45-0.60 Hz)")
    ax4.grid(True, alpha=0.3)
    
    # (e) Mode 3 zoom (0.70-0.85 Hz)
    ax5 = fig.add_subplot(2, 3, 6)
    for event in events:
        sub = df[df["event"] == event]
        row = get_representative_file(sub, maximize=(event != "ambient"))
        t, x, y, fs = read_txt_file(row["path"])
        x, y = demean(x), demean(y)
        f, sv1, sv2 = fdd_sv(x, y, fs, nperseg=16384)
        mask = (f >= 0.70) & (f <= 0.85)
        ax5.plot(f[mask], sv1[mask], color=colors[event], linewidth=2)
    
    ax5.axvline(0.77, color='green', linestyle='--', alpha=0.5)
    ax5.set_xlabel("Frequency (Hz)")
    ax5.set_title("(e) Mode 3 Zoom (0.70-0.85 Hz)")
    ax5.grid(True, alpha=0.3)
    
    fig.suptitle("Fig.6: Spectral Analysis — PSD + FDD with Mode Zooms", fontsize=12, fontweight='bold')
    fig.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "Fig06_spectral.png", dpi=300, bbox_inches="tight")
    print("Saved Fig06_spectral.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
