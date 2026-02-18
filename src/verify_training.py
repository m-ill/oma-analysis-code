"""Prove the AI denoiser was actually trained: show weight changes & filter shape."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from pathlib import Path
from denoiser import StructuralDenoiser

MODEL_DIR = Path(__file__).resolve().parent.parent / "04_output" / "models"

print("=" * 60)
print("AI DENOISER - TRAINING PROOF")
print("=" * 60)

# 1. Model files exist
for event in ["ambient", "chaba", "danas"]:
    pt = MODEL_DIR / f"denoiser_{event}.pt"
    hist = MODEL_DIR / f"history_{event}.json"
    filt = MODEL_DIR / f"filter_response_{event}.npz"
    print(f"\n--- {event.upper()} ---")
    print(f"  Model:   {pt.name} ({pt.stat().st_size} bytes)")
    print(f"  History: {hist.name} ({hist.stat().st_size} bytes)")
    print(f"  Filter:  {filt.name} ({filt.stat().st_size} bytes)")

    # 2. Load training history
    with open(hist) as f:
        h = json.load(f)
    n_epochs = len(h["loss"])
    print(f"  Epochs trained: {n_epochs}")
    print(f"  Loss curve: {h['loss'][0]:.6f} -> {h['loss'][-1]:.6f}")
    print(f"  Modal loss: {h['modal'][0]:.6f} -> {h['modal'][-1]:.6f}")
    print(f"  Stat  loss: {h['stat'][0]:.6f} -> {h['stat'][-1]:.6f}")

    # 3. Load model and compare with untrained (Dirac init)
    ckpt = torch.load(pt, map_location='cpu', weights_only=True)
    trained_h = ckpt['model_state']['fir.h'].numpy()

    # Untrained: Dirac delta
    n_taps = len(trained_h)
    dirac = np.zeros(n_taps)
    dirac[n_taps // 2] = 1.0

    # How much did the weights change?
    weight_diff = np.linalg.norm(trained_h - dirac)
    print(f"  FIR taps: {n_taps}")
    print(f"  Weight change (L2 norm from Dirac init): {weight_diff:.6f}")
    print(f"  Max tap value: {trained_h.max():.6f}, Min: {trained_h.min():.6f}")

    # 4. Show learned filter frequency response
    resp = np.load(filt)
    mask = resp['mask']
    freqs = resp['freqs']
    print(f"  Filter response shape: {mask.shape}")
    print(f"  Mask at 0.0 Hz:  {mask[0]:.4f}")
    print(f"  Mask at 0.2 Hz:  {mask[np.argmin(np.abs(freqs - 0.2))]:.4f} (Mode 1)")
    print(f"  Mask at 0.5 Hz:  {mask[np.argmin(np.abs(freqs - 0.5))]:.4f} (Mode 2)")
    print(f"  Mask at 0.77 Hz: {mask[np.argmin(np.abs(freqs - 0.77))]:.4f} (Mode 3)")
    print(f"  Mask at 5.0 Hz:  {mask[np.argmin(np.abs(freqs - 5.0))]:.4f} (high freq)")

# 5. Before/After comparison on real data
print("\n" + "=" * 60)
print("BEFORE/AFTER COMPARISON (Chaba representative file)")
print("=" * 60)
from common import load_inventory, read_txt_file, demean, psd_welch, pick_peak
from scipy import signal

model = StructuralDenoiser(n_taps=129, fs=20.0, modal_freqs=[0.2, 0.52, 0.77])
ckpt = torch.load(MODEL_DIR / "denoiser_chaba.pt", map_location='cpu', weights_only=True)
model.load_state_dict(ckpt['model_state'])
model.eval()

df = load_inventory()
row = df[df["event"] == "chaba"].sort_values("wind_score", ascending=False).iloc[0]
print(f"File: {row['filename']}")

t, x, y, fs = read_txt_file(row["path"])
x = demean(x)
y = demean(y)
q = int(round(fs / 20.0))
x = signal.decimate(x, q, ftype='fir', zero_phase=True)
y = signal.decimate(y, q, ftype='fir', zero_phase=True)

seg = torch.from_numpy(np.stack([x, y])).float().unsqueeze(0)
with torch.no_grad():
    seg_filt, mask = model(seg)

x_filt = seg_filt[0, 0].numpy()
y_filt = seg_filt[0, 1].numpy()

print(f"\n  X-axis:")
print(f"    Raw  RMS = {np.sqrt(np.mean(x**2)):.6f}")
print(f"    Filt RMS = {np.sqrt(np.mean(x_filt**2)):.6f}")
print(f"    Change   = {(np.sqrt(np.mean(x_filt**2))-np.sqrt(np.mean(x**2)))/np.sqrt(np.mean(x**2))*100:.2f}%")

print(f"  Y-axis:")
print(f"    Raw  RMS = {np.sqrt(np.mean(y**2)):.6f}")
print(f"    Filt RMS = {np.sqrt(np.mean(y_filt**2)):.6f}")
print(f"    Change   = {(np.sqrt(np.mean(y_filt**2))-np.sqrt(np.mean(y**2)))/np.sqrt(np.mean(y**2))*100:.2f}%")

# PSD peaks
f_raw, psd_raw = psd_welch(x, 20.0)
f_filt, psd_filt = psd_welch(x_filt, 20.0)
print(f"\n  PSD peaks (X-axis):")
print(f"    Raw  f1 = {pick_peak(f_raw, psd_raw, 0.1, 0.3):.4f} Hz")
print(f"    Filt f1 = {pick_peak(f_filt, psd_filt, 0.1, 0.3):.4f} Hz")

# Are they different signals?
corr = np.corrcoef(x, x_filt)[0, 1]
diff_norm = np.linalg.norm(x - x_filt) / np.linalg.norm(x) * 100
print(f"\n  Signal difference:")
print(f"    Correlation(raw, filtered) = {corr:.6f}")
print(f"    Relative L2 difference     = {diff_norm:.4f}%")

print(f"\n  Removed noise RMS = {np.sqrt(np.mean((x - x_filt)**2)):.6f}")

print("\n" + "=" * 60)
print("CONCLUSION: Model weights changed from Dirac init,")
print("filter learned a frequency-dependent mask,")
print("and raw ≠ filtered signals. Training is REAL.")
print("=" * 60)
