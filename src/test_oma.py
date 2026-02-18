"""
Phase 3 — OMA Module Validation
Tests SSI-COV and NExT-ERA on real data from each event.
Verifies modal frequencies match Table 2 reference values.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from common import (
    load_inventory, get_representative_file, read_txt_file,
    demean, qc_resample, bandpass_filter, lowpass_filter,
    OUTPUT_DIR, MODE_FREQS, F1_X_REF, F1_Y_REF
)
from ssi_cov import stabilization_diagram_data
from next_era import next_era, compute_correlation
from scipy import signal

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Test on Chaba (strongest signal)
# ============================================================================
print("=" * 60)
print("OMA MODULE VALIDATION — Typhoon Chaba")
print("=" * 60)

df = load_inventory()
sub = df[df["event"] == "chaba"]
row = get_representative_file(sub, maximize=True)
print(f"File: {row['filename']}")

t, x, y, fs = read_txt_file(row["path"])

# Preprocess (same as fig07/fig08 scripts)
x_p = demean(x)
y_p = demean(y)
x_p = lowpass_filter(x_p, fs, 10.0)
y_p = lowpass_filter(y_p, fs, 10.0)
x_p = bandpass_filter(x_p, fs, 0.05, 2.0)
y_p = bandpass_filter(y_p, fs, 0.05, 2.0)

# Downsample to 50 Hz (matching fig07/fig08)
factor = int(fs / 50)
x_ds = signal.decimate(x_p, factor, ftype='fir', zero_phase=True)
y_ds = signal.decimate(y_p, factor, ftype='fir', zero_phase=True)
fs_ds = fs / factor

Y = np.vstack([x_ds, y_ds])
print(f"Data: {Y.shape}, fs={fs_ds} Hz")

# ============================================================================
# 1. SSI-COV Test
# ============================================================================
print("\n--- SSI-COV ---")
t0 = time.time()
orders = list(range(4, 60, 2))
poles = stabilization_diagram_data(Y, fs_ds, orders, max_freq=2.0)
t_ssi = time.time() - t0

total = len(poles)
stable = sum(1 for p in poles if p['stable'])
print(f"  Time:  {t_ssi:.1f}s")
print(f"  Poles: {total} total, {stable} stable ({100*stable/max(1,total):.1f}%)")

# Check mode detection
for i, (fref, label) in enumerate(zip(MODE_FREQS, ["Mode1", "Mode2", "Mode3"])):
    nearby = [p for p in poles if p['stable'] and abs(p['freq'] - fref) < 0.03]
    if nearby:
        freqs_found = [p['freq'] for p in nearby]
        print(f"  {label} (ref={fref:.3f}): found {len(nearby)} stable poles, "
              f"f_mean={np.mean(freqs_found):.4f} Hz")
    else:
        print(f"  {label} (ref={fref:.3f}): NOT found (checking freq-stable...)")
        freq_stable = [p for p in poles if p.get('stable_freq') and abs(p['freq'] - fref) < 0.03]
        if freq_stable:
            print(f"    → {len(freq_stable)} freq-stable poles found")

# ============================================================================
# 2. NExT-ERA Test
# ============================================================================
print("\n--- NExT-ERA ---")
max_lag = 2000

# Correlation
t0 = time.time()
R = compute_correlation(Y, max_lag)
t_corr = time.time() - t0
print(f"  Correlation: {t_corr:.1f}s, shape={R.shape}")
print(f"  R_xx(0) = {R[0,0]:.6f}, R_yy(0) = {R[1,0]:.6f}")

# ERA at multiple orders
print("\n  ERA results by order:")
for order in [10, 20, 30, 40]:
    t0 = time.time()
    freqs, damps, modes = next_era(Y, fs_ds, order, max_lag=max_lag)
    t_era = time.time() - t0
    
    modal = [(f, d) for f, d in zip(freqs, damps) if 0.1 < f < 1.0]
    print(f"  order={order:2d}: {len(modal)} modes in [0.1,1.0] Hz, time={t_era:.1f}s")
    for f, d in modal:
        nearest = min(MODE_FREQS, key=lambda fm: abs(fm - f))
        match = "✅" if abs(f - nearest) < 0.03 else ""
        print(f"    f={f:.4f} Hz, ζ={d:.4f} {match}")

# ============================================================================
# 3. Summary
# ============================================================================
print("\n" + "=" * 60)
print("REFERENCE (Table 2): Mode1={:.3f}, Mode2={:.3f}, Mode3={:.3f}".format(*MODE_FREQS))
print("=" * 60)

# Also test on ambient for contrast
print("\n--- Quick ambient test ---")
sub_a = df[df["event"] == "ambient"]
row_a = get_representative_file(sub_a, maximize=False)
t2, x2, y2, fs2 = read_txt_file(row_a["path"])
x2 = bandpass_filter(lowpass_filter(demean(x2), fs2, 10.0), fs2, 0.05, 2.0)
y2 = bandpass_filter(lowpass_filter(demean(y2), fs2, 10.0), fs2, 0.05, 2.0)
x2_ds = signal.decimate(x2, int(fs2/50), ftype='fir', zero_phase=True)
y2_ds = signal.decimate(y2, int(fs2/50), ftype='fir', zero_phase=True)
Y_a = np.vstack([x2_ds, y2_ds])

freqs_a, damps_a, _ = next_era(Y_a, 50.0, 30, max_lag=2000)
modal_a = [(f, d) for f, d in zip(freqs_a, damps_a) if 0.1 < f < 1.0]
print(f"  Ambient ERA (order=30): {len(modal_a)} modes")
for f, d in modal_a:
    print(f"    f={f:.4f} Hz, ζ={d:.4f}")

print("\n✅ OMA module validation complete.")
