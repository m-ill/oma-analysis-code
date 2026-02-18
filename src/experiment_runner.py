"""
Phase 4 — 36-Combination Experiment Runner

Experiment matrix:
  3 events × 4 preprocessing × 3 OMA = 36 combinations

Events:     ambient, chaba, danas
Preprocess: raw, stat, denoise, full
OMA:        FDD, SSI-COV, NExT-ERA

Each combination:
  - Process all 10-min segments (best 2-hour window)
  - Extract modal frequencies (f1, f2, f3) per segment
  - Compute statistics: mean, std, CV, MAE vs reference

Output: experiment_results.csv (all segments), summary_table.csv (per-combo stats)
"""
import sys, os, time, traceback
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal as sig

from common import (
    load_inventory, read_txt_file, demean, qc_resample,
    psd_welch, fdd_first_sv, pick_peak, stationarity_score,
    bandpass_filter, get_best_window,
    OUTPUT_DIR, MODE_FREQS, F1_X_REF, F1_Y_REF
)

# Reference modal frequencies (Hz) from Table 2
REF_FREQS = {
    'f1': 0.200,   # Mode 1 (X-dir dominant)
    'f2': 0.520,   # Mode 2
    'f3': 0.770,   # Mode 3
}

# OMA frequency search bands (Hz)
SEARCH_BANDS = {
    'f1': (0.12, 0.28),
    'f2': (0.40, 0.65),
    'f3': (0.65, 0.90),
}


# ============================================================
# Preprocessing methods
# ============================================================

def preprocess_raw(x, y, fs):
    """
    'raw': QC only — demean + downsample + bandpass.
    Standard preprocessing without any enhancement.
    """
    x = demean(x)
    y = demean(y)
    if fs > 25:
        q = int(round(fs / 20.0))
        x = sig.decimate(x, q, ftype='fir', zero_phase=True)
        y = sig.decimate(y, q, ftype='fir', zero_phase=True)
        fs = fs / q
    x = bandpass_filter(x, fs, 0.05, 2.0, order=4)
    y = bandpass_filter(y, fs, 0.05, 2.0, order=4)
    return x, y, fs


def preprocess_stat(x, y, fs):
    """
    'stat': QC + stationarity-based window selection.
    Select the most stationary 50% of the signal.
    """
    x, y, fs = preprocess_raw(x, y, fs)
    # Split into 10 sub-windows, select most stationary 50%
    N = len(x)
    n_win = 10
    win_len = N // n_win
    rms_vals = []
    for i in range(n_win):
        seg = x[i*win_len:(i+1)*win_len]
        rms_vals.append(np.sqrt(np.mean(seg**2)))
    rms_vals = np.array(rms_vals)
    median_rms = np.median(rms_vals)
    # Keep windows with RMS within 50% of median
    keep = np.abs(rms_vals - median_rms) / (median_rms + 1e-12) < 0.5
    if keep.sum() < 3:
        keep = np.ones(n_win, dtype=bool)  # fallback: keep all
    # Concatenate selected windows
    x_out = np.concatenate([x[i*win_len:(i+1)*win_len] for i in range(n_win) if keep[i]])
    y_out = np.concatenate([y[i*win_len:(i+1)*win_len] for i in range(n_win) if keep[i]])
    return x_out, y_out, fs


def preprocess_denoise(x, y, fs):
    """
    'denoise': QC + AI denoising (learned FIR filter).
    """
    import torch
    from denoiser import StructuralDenoiser

    x = demean(x)
    y = demean(y)
    if fs > 25:
        q = int(round(fs / 20.0))
        x = sig.decimate(x, q, ftype='fir', zero_phase=True)
        y = sig.decimate(y, q, ftype='fir', zero_phase=True)
        fs = fs / q

    # Load event-specific model (determined at runtime)
    seg = np.stack([x, y])
    x_tensor = torch.from_numpy(seg).float().unsqueeze(0)

    with torch.no_grad():
        x_filtered, _ = _DENOISER_MODEL(x_tensor)

    x_filt = x_filtered[0, 0].numpy()
    y_filt = x_filtered[0, 1].numpy()
    return x_filt, y_filt, fs


def preprocess_full(x, y, fs):
    """
    'full': QC + AI denoising + stationarity window selection.
    """
    x, y, fs = preprocess_denoise(x, y, fs)
    # Then stationarity selection on denoised signal
    N = len(x)
    n_win = 10
    win_len = N // n_win
    rms_vals = []
    for i in range(n_win):
        seg = x[i*win_len:(i+1)*win_len]
        rms_vals.append(np.sqrt(np.mean(seg**2)))
    rms_vals = np.array(rms_vals)
    median_rms = np.median(rms_vals)
    keep = np.abs(rms_vals - median_rms) / (median_rms + 1e-12) < 0.5
    if keep.sum() < 3:
        keep = np.ones(n_win, dtype=bool)
    x_out = np.concatenate([x[i*win_len:(i+1)*win_len] for i in range(n_win) if keep[i]])
    y_out = np.concatenate([y[i*win_len:(i+1)*win_len] for i in range(n_win) if keep[i]])
    return x_out, y_out, fs


PREPROCESS_METHODS = {
    'raw': preprocess_raw,
    'stat': preprocess_stat,
    'denoise': preprocess_denoise,
    'full': preprocess_full,
}


# ============================================================
# OMA methods
# ============================================================

def oma_fdd(x, y, fs):
    """FDD: extract modal frequencies from first singular value."""
    f, sv = fdd_first_sv(x, y, fs)
    result = {}
    for mode, (flo, fhi) in SEARCH_BANDS.items():
        fp = pick_peak(f, sv, flo, fhi)
        result[mode] = fp if fp > 0 else np.nan
    return result


def oma_ssi(x, y, fs):
    """SSI-COV: extract stable pole frequencies."""
    from ssi_cov import stabilization_diagram_data
    Y = np.vstack([x, y])
    orders = list(range(4, 60, 2))
    poles = stabilization_diagram_data(Y, fs, orders,
                                        tol_freq=0.02, tol_damp=0.10,
                                        max_damp=0.20, max_freq=fs/2)
    result = {}
    for mode, (flo, fhi) in SEARCH_BANDS.items():
        stable_in_band = [p for p in poles
                         if p.get('stable', False)
                         and flo <= p['freq'] <= fhi]
        if stable_in_band:
            freqs = [p['freq'] for p in stable_in_band]
            result[mode] = np.median(freqs)
        else:
            # Fallback: use freq-stable poles
            freq_stable = [p for p in poles
                          if p.get('stable_freq', False)
                          and flo <= p['freq'] <= fhi
                          and 0 < p.get('damp', 0.1) < 0.20]
            if freq_stable:
                freqs = [p['freq'] for p in freq_stable]
                result[mode] = np.median(freqs)
            else:
                result[mode] = np.nan
    return result


def oma_era(x, y, fs):
    """NExT-ERA: extract modal frequencies."""
    from next_era import next_era
    Y = np.vstack([x, y])
    freqs, damps, modes = next_era(Y, fs, order=30)
    result = {}
    for mode, (flo, fhi) in SEARCH_BANDS.items():
        in_band = [(f, d) for f, d in zip(freqs, damps)
                   if flo <= f <= fhi and 0 < d < 0.20]
        if in_band:
            # Pick mode with lowest damping (most physical)
            best = min(in_band, key=lambda x: x[1])
            result[mode] = best[0]
        else:
            result[mode] = np.nan
    return result


OMA_METHODS = {
    'FDD': oma_fdd,
    'SSI-COV': oma_ssi,
    'NExT-ERA': oma_era,
}


# ============================================================
# Denoiser model cache
# ============================================================
_DENOISER_MODEL = None
_DENOISER_EVENT = None


def _load_denoiser(event):
    """Load and cache event-specific denoiser model."""
    global _DENOISER_MODEL, _DENOISER_EVENT
    if _DENOISER_EVENT == event:
        return

    import torch
    from denoiser import StructuralDenoiser

    model_dir = OUTPUT_DIR / "models"
    ckpt_path = model_dir / f"denoiser_{event}.pt"
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    model = StructuralDenoiser(
        n_taps=cfg['n_taps'], fs=cfg['fs'], modal_freqs=cfg['modal_freqs']
    )
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    _DENOISER_MODEL = model
    _DENOISER_EVENT = event


# ============================================================
# Main experiment loop
# ============================================================

def run_experiment(events=None, preprocs=None, omas=None,
                   n_files=12, verbose=True):
    """
    Run the full 36-combination experiment.

    Parameters
    ----------
    events : list, optional
        Events to test. Default: ['ambient', 'chaba', 'danas']
    preprocs : list, optional
        Preprocessing methods. Default: ['raw', 'stat', 'denoise', 'full']
    omas : list, optional
        OMA methods. Default: ['FDD', 'SSI-COV', 'NExT-ERA']
    n_files : int
        Number of files per event (from best 2hr window).

    Returns
    -------
    df_all : DataFrame — per-segment results
    df_summary : DataFrame — per-combination statistics
    """
    if events is None:
        events = ['ambient', 'chaba', 'danas']
    if preprocs is None:
        preprocs = ['raw', 'stat', 'denoise', 'full']
    if omas is None:
        omas = ['FDD', 'SSI-COV', 'NExT-ERA']

    inv = load_inventory()
    all_results = []

    total = len(events) * len(preprocs) * len(omas)
    combo_idx = 0

    for event in events:
        # Get best 2-hour window
        sub = inv[inv['event'] == event]
        best = get_best_window(sub, n_files=n_files)
        if verbose:
            print(f"\n{'='*70}")
            print(f"EVENT: {event} ({len(best)} segments)")
            print(f"{'='*70}")

        # Preload denoiser for this event (if needed)
        if any(p in preprocs for p in ['denoise', 'full']):
            try:
                _load_denoiser(event)
            except Exception as e:
                print(f"  Warning: cannot load denoiser for {event}: {e}")

        for preproc_name in preprocs:
            preproc_fn = PREPROCESS_METHODS[preproc_name]

            for oma_name in omas:
                oma_fn = OMA_METHODS[oma_name]
                combo_idx += 1

                if verbose:
                    print(f"\n  [{combo_idx}/{total}] {event} / {preproc_name} / {oma_name}")

                for seg_idx, (_, row) in enumerate(best.iterrows()):
                    t0 = time.time()
                    record = {
                        'event': event,
                        'preprocess': preproc_name,
                        'oma': oma_name,
                        'segment': seg_idx,
                        'filename': row.get('filename', ''),
                    }

                    try:
                        # 1. Load raw data
                        t, x, y, fs = read_txt_file(row['path'])

                        # 2. Preprocess
                        x_p, y_p, fs_p = preproc_fn(x, y, fs)

                        # 3. OMA
                        modes = oma_fn(x_p, y_p, fs_p)

                        # 4. Record results
                        for mode_key, freq in modes.items():
                            record[mode_key] = freq
                            ref = REF_FREQS[mode_key]
                            record[f'{mode_key}_error'] = abs(freq - ref) if not np.isnan(freq) else np.nan

                        # 5. Stationarity of preprocessed signal
                        record['cv_x'] = stationarity_score(x_p, fs_p)
                        record['cv_y'] = stationarity_score(y_p, fs_p)
                        record['rms_x'] = np.sqrt(np.mean(x_p**2))
                        record['rms_y'] = np.sqrt(np.mean(y_p**2))
                        record['n_samples'] = len(x_p)
                        record['time_sec'] = time.time() - t0
                        record['status'] = 'OK'

                    except Exception as e:
                        record['status'] = f'ERROR: {str(e)[:80]}'
                        record['time_sec'] = time.time() - t0

                    all_results.append(record)

                # Print combo summary
                if verbose:
                    combo_df = pd.DataFrame([r for r in all_results
                                            if r['event'] == event
                                            and r['preprocess'] == preproc_name
                                            and r['oma'] == oma_name
                                            and r['status'] == 'OK'])
                    if len(combo_df) > 0:
                        for mk in ['f1', 'f2', 'f3']:
                            if mk in combo_df.columns:
                                vals = combo_df[mk].dropna()
                                if len(vals) > 0:
                                    print(f"    {mk}: mean={vals.mean():.4f}, "
                                          f"std={vals.std():.4f}, "
                                          f"CV={vals.std()/vals.mean()*100:.1f}%, "
                                          f"MAE={combo_df[f'{mk}_error'].dropna().mean():.4f}")

    # Assemble full results
    df_all = pd.DataFrame(all_results)

    # Compute summary statistics per combination
    summary_rows = []
    for event in events:
        for preproc in preprocs:
            for oma in omas:
                mask = ((df_all['event'] == event) &
                        (df_all['preprocess'] == preproc) &
                        (df_all['oma'] == oma) &
                        (df_all['status'] == 'OK'))
                sub = df_all[mask]
                row = {
                    'event': event,
                    'preprocess': preproc,
                    'oma': oma,
                    'n_ok': len(sub),
                }
                for mk in ['f1', 'f2', 'f3']:
                    if mk in sub.columns:
                        vals = sub[mk].dropna()
                        row[f'{mk}_mean'] = vals.mean() if len(vals) > 0 else np.nan
                        row[f'{mk}_std'] = vals.std() if len(vals) > 1 else np.nan
                        row[f'{mk}_cv'] = (vals.std() / vals.mean() * 100
                                          if len(vals) > 1 and vals.mean() > 0 else np.nan)
                        err_col = f'{mk}_error'
                        if err_col in sub.columns:
                            row[f'{mk}_mae'] = sub[err_col].dropna().mean()
                    else:
                        row[f'{mk}_mean'] = np.nan
                        row[f'{mk}_std'] = np.nan
                        row[f'{mk}_cv'] = np.nan
                        row[f'{mk}_mae'] = np.nan

                # Average stationarity
                if 'cv_x' in sub.columns:
                    row['cv_x_mean'] = sub['cv_x'].mean()
                    row['cv_y_mean'] = sub['cv_y'].mean()
                row['time_mean'] = sub['time_sec'].mean() if 'time_sec' in sub.columns else np.nan
                summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    return df_all, df_summary


def save_results(df_all, df_summary, output_dir=None):
    """Save experiment results to CSV."""
    if output_dir is None:
        output_dir = OUTPUT_DIR / "experiments"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Raw results
    all_path = output_dir / "experiment_results.csv"
    df_all.to_csv(all_path, index=False)
    print(f"\nSaved: {all_path} ({len(df_all)} rows)")

    # Summary
    sum_path = output_dir / "summary_table.csv"
    df_summary.to_csv(sum_path, index=False)
    print(f"Saved: {sum_path} ({len(df_summary)} rows)")

    # Also generate formatted tables for the paper
    _generate_paper_tables(df_summary, output_dir)


def _generate_paper_tables(df_summary, output_dir):
    """Generate LaTeX-ready tables for the paper."""

    # Table 3: Frequency accuracy & repeatability
    print(f"\n{'='*70}")
    print("TABLE 3: Modal Frequency Accuracy & Repeatability")
    print(f"{'='*70}")
    print(f"{'Event':<10} {'Preproc':<10} {'OMA':<10} "
          f"{'f1_mean':>8} {'f1_std':>8} {'f1_CV%':>7} {'f1_MAE':>8} "
          f"{'f2_mean':>8} {'f2_MAE':>8} "
          f"{'f3_mean':>8} {'f3_MAE':>8}")
    print("-" * 100)
    for _, r in df_summary.iterrows():
        print(f"{r['event']:<10} {r['preprocess']:<10} {r['oma']:<10} "
              f"{r.get('f1_mean', np.nan):8.4f} {r.get('f1_std', np.nan):8.4f} "
              f"{r.get('f1_cv', np.nan):7.2f} {r.get('f1_mae', np.nan):8.4f} "
              f"{r.get('f2_mean', np.nan):8.4f} {r.get('f2_mae', np.nan):8.4f} "
              f"{r.get('f3_mean', np.nan):8.4f} {r.get('f3_mae', np.nan):8.4f}")

    # Save as LaTeX table
    latex_path = output_dir / "table3_accuracy.tex"
    with open(latex_path, 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\caption{Modal frequency accuracy and repeatability (36 combinations)}\n")
        f.write("\\label{tab:accuracy}\n")
        f.write("\\centering\\small\n")
        f.write("\\begin{tabular}{llll rrr rrr}\n")
        f.write("\\hline\n")
        f.write("Event & Preproc. & OMA & "
                "$\\bar{f}_1$ & $\\sigma_{f_1}$ & MAE$_1$ & "
                "$\\bar{f}_2$ & MAE$_2$ & "
                "$\\bar{f}_3$ & MAE$_3$ \\\\\n")
        f.write(" & & & (Hz) & (Hz) & (Hz) & (Hz) & (Hz) & (Hz) & (Hz) \\\\\n")
        f.write("\\hline\n")
        for _, r in df_summary.iterrows():
            def fmt(v):
                return f"{v:.4f}" if not np.isnan(v) else "---"
            f.write(f"{r['event']} & {r['preprocess']} & {r['oma']} & "
                    f"{fmt(r.get('f1_mean', np.nan))} & "
                    f"{fmt(r.get('f1_std', np.nan))} & "
                    f"{fmt(r.get('f1_mae', np.nan))} & "
                    f"{fmt(r.get('f2_mean', np.nan))} & "
                    f"{fmt(r.get('f2_mae', np.nan))} & "
                    f"{fmt(r.get('f3_mean', np.nan))} & "
                    f"{fmt(r.get('f3_mae', np.nan))} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"\nSaved LaTeX: {latex_path.name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run 36-combination experiment")
    parser.add_argument("--events", nargs='+',
                        default=['ambient', 'chaba', 'danas'])
    parser.add_argument("--preprocs", nargs='+',
                        default=['raw', 'stat', 'denoise', 'full'])
    parser.add_argument("--omas", nargs='+',
                        default=['FDD', 'SSI-COV', 'NExT-ERA'])
    parser.add_argument("--n_files", type=int, default=12)
    args = parser.parse_args()

    print("=" * 70)
    print("36-COMBINATION EXPERIMENT RUNNER")
    print(f"Events: {args.events}")
    print(f"Preprocess: {args.preprocs}")
    print(f"OMA: {args.omas}")
    print(f"Files per event: {args.n_files}")
    print(f"Total combinations: {len(args.events) * len(args.preprocs) * len(args.omas)}")
    print("=" * 70)

    t0 = time.time()
    df_all, df_summary = run_experiment(
        events=args.events,
        preprocs=args.preprocs,
        omas=args.omas,
        n_files=args.n_files,
    )
    elapsed = time.time() - t0

    save_results(df_all, df_summary)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT COMPLETE: {len(df_all)} segment results, {elapsed:.1f}s total")
    print(f"{'='*70}")
