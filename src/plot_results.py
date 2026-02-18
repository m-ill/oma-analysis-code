"""
Generate Figures 9 and 10 for the paper.

Figure 9: PSD Overlay (Raw vs Denoised)
  - Plots PSD of a representative Chaba segment before and after AI denoising.
  - Highlights modal frequencies and noise reduction.

Figure 10: Repeatability Boxplots
  - Comparis of Mode 1 frequency distribution across 36 combinations.
  - Grouped by Event, Preprocessing, and OMA method.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from common import (
    load_inventory, read_txt_file, demean, qc_resample,
    psd_welch, OUTPUT_DIR, MODE_FREQS
)
from denoiser import StructuralDenoiser
import torch

plt.style.use('seaborn-v0_8-paper')

def plot_fig09_psd_overlay(output_dir):
    """
    Figure 9: AI Denoising Effect (PSD Comparison).
    """
    # 1. Load representative Chaba file
    df = load_inventory()
    # Pick a high-wind-score file
    row = df[df["event"] == "chaba"].sort_values("wind_score", ascending=False).iloc[0]
    
    t, x, y, fs = read_txt_file(row["path"])
    x = demean(x)
    if fs > 25:
        from scipy import signal as sig
        q = int(round(fs / 20.0))
        x = sig.decimate(x, q, ftype='fir', zero_phase=True)
        fs = fs / q

    # 2. Apply AI Denoiser
    model_path = OUTPUT_DIR / "models" / "denoiser_chaba.pt"
    ckpt = torch.load(model_path, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    model = StructuralDenoiser(n_taps=cfg['n_taps'], fs=cfg['fs'], modal_freqs=cfg['modal_freqs'])
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    x_tensor = torch.from_numpy(np.stack([x, x])).float().unsqueeze(0) # Duplicate for dummy Y
    with torch.no_grad():
        x_filt_tensor, _ = model(x_tensor)
    x_filt = x_filt_tensor[0, 0].numpy()

    # 3. Compute PSD
    f_raw, psd_raw = psd_welch(x, fs, nperseg=2048)
    f_filt, psd_filt = psd_welch(x_filt, fs, nperseg=2048)

    # 4. Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.semilogy(f_raw, psd_raw, 'gray', alpha=0.5, label='Raw (Low-pass filtered)')
    ax.semilogy(f_filt, psd_filt, 'r-', linewidth=1.5, label='AI Denoised')
    
    # Highlight modes
    for i, fmode in enumerate(MODE_FREQS):
        ax.axvline(fmode, color='b', linestyle='--', alpha=0.7)
        ax.text(fmode, max(psd_raw)*1.2, f'Mode {i+1}\n{fmode} Hz', 
                ha='center', va='bottom', color='b', fontsize=9)

    ax.set_xlim(0, 1.0)
    ax.set_ylim(1e-8, 1e-1)
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('PSD ((m/s²)/Hz)', fontsize=12)
    ax.set_title(f'Figure 9: AI Denoising Effect on Typhoon Chaba Data\n({row["filename"]})', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, which='both', linestyle=':', alpha=0.6)
    
    out_path = output_dir / "fig09_psd_overlay.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"Saved: {out_path.name}")
    plt.close()


def plot_fig10_repeatability(output_dir):
    """
    Figure 10: Mode 1 Frequency Identification Repeatability (Boxplot).
    Reads experiment_results.csv.
    """
    csv_path = OUTPUT_DIR / "experiments" / "experiment_results.csv"
    if not csv_path.exists():
        print("experiment_results.csv not found, skipping Fig 10")
        return
        
    df = pd.read_csv(csv_path)
    df = df[df['status'] == 'OK']

    # Filter for Chaba event only (most critical)
    df = df[df['event'] == 'chaba']

    # Group key: Preproc + OMA
    df['Method'] = df['preprocess'] + '\n' + df['oma']
    
    # Order: Raw -> Stat -> Denoise -> Full
    order_pre = ['raw', 'stat', 'denoise', 'full']
    order_oma = ['FDD', 'SSI-COV', 'NExT-ERA']
    labels = []
    data = []
    
    for p in order_pre:
        for o in order_oma:
            label = f"{p}\n{o}"
            vals = df[(df['preprocess'] == p) & (df['oma'] == o)]['f1'].dropna()
            if len(vals) > 0:
                data.append(vals)
                labels.append(label)

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))
    
    ax.boxplot(data, labels=labels, showmeans=True, 
               patch_artist=True, 
               boxprops=dict(facecolor='lightblue', alpha=0.7),
               medianprops=dict(color='red'),
               meanprops=dict(marker='D', markeredgecolor='black', markerfacecolor='green'))
    
    # Reference line
    f1_ref = 0.200 # Table 2
    ax.axhline(f1_ref, color='r', linestyle='--', linewidth=1.5, label=f'Reference ({f1_ref} Hz)')
    
    ax.set_ylabel('Identified Mode 1 Frequency (Hz)', fontsize=12)
    ax.set_title('Figure 10: Repeatability of Mode 1 Identification (Typhoon Chaba)', fontsize=14)
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.xticks(rotation=45)
    
    out_path = output_dir / "fig10_repeatability.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"Saved: {out_path.name}")
    plt.close()

if __name__ == "__main__":
    output_dir = OUTPUT_DIR / "experiments"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating Figure 9...")
    plot_fig09_psd_overlay(output_dir)
    
    print("Generating Figure 10...")
    plot_fig10_repeatability(output_dir)
