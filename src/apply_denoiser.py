"""
Apply trained denoiser to acceleration records and compare results.

Outputs:
  - Filtered time-domain signals (.npz)
  - PSD comparison plots (before/after)
  - Summary CSV with modal frequency errors
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import json
from pathlib import Path
from common import (
    load_inventory, read_txt_file, demean, qc_resample,
    psd_welch, fdd_first_sv, pick_peak,
    OUTPUT_DIR, MODE_FREQS, F1_X_REF, F1_Y_REF
)
from denoiser import StructuralDenoiser


def load_model(event, model_dir=None):
    """Load a trained denoiser model."""
    if model_dir is None:
        model_dir = OUTPUT_DIR / "models"
    model_dir = Path(model_dir)

    ckpt_path = model_dir / f"denoiser_{event}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = ckpt['config']

    model = StructuralDenoiser(
        n_taps=cfg['n_taps'],
        fs=cfg['fs'],
        modal_freqs=cfg['modal_freqs']
    )
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, cfg


def apply_denoiser_to_file(model, filepath, fs_target=20.0):
    """
    Apply denoiser to a single acceleration file.

    Returns
    -------
    result : dict with keys:
        'raw_x', 'raw_y'     : raw demeaned signals at fs_target
        'filt_x', 'filt_y'   : filtered signals
        'mask'                : learned spectral mask
        'fs'                  : sampling frequency
    """
    t, x, y, fs = read_txt_file(filepath)
    x = demean(x)
    y = demean(y)

    if abs(fs - fs_target) > 0.1:
        from scipy import signal as sig
        q = int(round(fs / fs_target))
        x = sig.decimate(x, q, ftype='fir', zero_phase=True)
        y = sig.decimate(y, q, ftype='fir', zero_phase=True)

    # Stack to (1, 2, N)
    seg = np.stack([x, y])
    x_tensor = torch.from_numpy(seg).float().unsqueeze(0)

    with torch.no_grad():
        x_filtered, mask = model(x_tensor)

    x_filt = x_filtered[0].numpy()
    return {
        'raw_x': x, 'raw_y': y,
        'filt_x': x_filt[0], 'filt_y': x_filt[1],
        'mask': mask.numpy(),
        'fs': fs_target,
    }


def evaluate_denoising(result, event_name=""):
    """
    Evaluate denoising quality via PSD and modal frequency comparison.

    Returns
    -------
    metrics : dict
    """
    fs = result['fs']
    metrics = {'event': event_name}

    for label, raw, filt in [('x', result['raw_x'], result['filt_x']),
                              ('y', result['raw_y'], result['filt_y'])]:
        # RMS reduction
        rms_raw = np.sqrt(np.mean(raw ** 2))
        rms_filt = np.sqrt(np.mean(filt ** 2))
        metrics[f'rms_raw_{label}'] = rms_raw
        metrics[f'rms_filt_{label}'] = rms_filt
        metrics[f'rms_reduction_{label}'] = (rms_raw - rms_filt) / rms_raw

        # PSD peak detection
        f_raw, psd_raw = psd_welch(raw, fs)
        f_filt, psd_filt = psd_welch(filt, fs)

        peak_raw = pick_peak(f_raw, psd_raw, 0.1, 0.3)
        peak_filt = pick_peak(f_filt, psd_filt, 0.1, 0.3)
        metrics[f'f1_raw_{label}'] = peak_raw
        metrics[f'f1_filt_{label}'] = peak_filt

    # FDD comparison
    f_r, sv_r = fdd_first_sv(result['raw_x'], result['raw_y'], fs)
    f_f, sv_f = fdd_first_sv(result['filt_x'], result['filt_y'], fs)

    for i, fref in enumerate(MODE_FREQS):
        bw = 0.05
        p_raw = pick_peak(f_r, sv_r, fref - bw, fref + bw)
        p_filt = pick_peak(f_f, sv_f, fref - bw, fref + bw)
        metrics[f'fdd_mode{i+1}_raw'] = p_raw
        metrics[f'fdd_mode{i+1}_filt'] = p_filt
        if p_raw > 0:
            metrics[f'fdd_mode{i+1}_shift'] = abs(p_filt - p_raw)

    # Stationarity improvement
    from common import stationarity_score
    cv_raw_x = stationarity_score(result['raw_x'], fs)
    cv_filt_x = stationarity_score(result['filt_x'], fs)
    cv_raw_y = stationarity_score(result['raw_y'], fs)
    cv_filt_y = stationarity_score(result['filt_y'], fs)
    metrics['cv_raw_x'] = cv_raw_x
    metrics['cv_filt_x'] = cv_filt_x
    metrics['cv_raw_y'] = cv_raw_y
    metrics['cv_filt_y'] = cv_filt_y

    return metrics


def apply_to_event(event, model_dir=None, output_dir=None, max_files=None):
    """
    Apply denoiser to all files in an event and save results.
    """
    model, cfg = load_model(event, model_dir)

    df = load_inventory()
    sub = df[df["event"] == event].sort_values("dt_start")
    if max_files:
        sub = sub.head(max_files)

    if output_dir is None:
        output_dir = OUTPUT_DIR / "denoised"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    for _, row in sub.iterrows():
        try:
            result = apply_denoiser_to_file(model, row["path"], cfg['fs'])
            metrics = evaluate_denoising(result, event)
            metrics['filename'] = row.get('filename', '')
            all_metrics.append(metrics)

            # Save filtered data
            out_path = output_dir / f"{event}_{Path(row['filename']).stem}_denoised.npz"
            np.savez_compressed(out_path,
                                raw_x=result['raw_x'], raw_y=result['raw_y'],
                                filt_x=result['filt_x'], filt_y=result['filt_y'],
                                mask=result['mask'], fs=result['fs'])
        except Exception as e:
            print(f"  Error {row.get('filename','?')}: {e}")

    # Save metrics CSV
    import pandas as pd
    df_metrics = pd.DataFrame(all_metrics)
    csv_path = output_dir / f"denoising_metrics_{event}.csv"
    df_metrics.to_csv(csv_path, index=False)
    print(f"  Saved {len(all_metrics)} results → {csv_path.name}")

    return all_metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Apply trained denoiser")
    parser.add_argument("--event", default="chaba",
                        choices=["ambient", "chaba", "danas", "all"])
    parser.add_argument("--max_files", type=int, default=None)
    args = parser.parse_args()

    events = ["ambient", "chaba", "danas"] if args.event == "all" else [args.event]

    for event in events:
        print(f"\n{'='*60}")
        print(f"Applying denoiser to: {event}")
        print(f"{'='*60}")
        apply_to_event(event, max_files=args.max_files)
