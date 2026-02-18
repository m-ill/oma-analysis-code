"""
Training script for the Learnable FIR Denoiser.

Self-supervised training on typhoon acceleration data:
  1. Load 10-minute records from each event
  2. Train learnable FIR filter per event (or shared)
  3. Physics loss: modal preservation + stationarity + smoothness
  4. Save trained model + diagnostics
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from pathlib import Path
from common import (
    load_inventory, read_txt_file, demean, qc_resample,
    bandpass_filter, lowpass_filter, OUTPUT_DIR, MODE_FREQS
)
from denoiser import StructuralDenoiser


def prepare_dataset(event, fs_target=20.0, max_files=None):
    """
    Load and preprocess acceleration records for training.

    Parameters
    ----------
    event : str
        Event name ('ambient', 'chaba', 'danas').
    fs_target : float
        Target sampling frequency after resampling.
    max_files : int, optional
        Limit number of files (for quick testing).

    Returns
    -------
    segments : list of ndarray, each shape (2, n_samples)
    """
    df = load_inventory()
    sub = df[df["event"] == event].sort_values("dt_start")
    if max_files:
        sub = sub.head(max_files)

    segments = []
    for _, row in sub.iterrows():
        try:
            t, x, y, fs = read_txt_file(row["path"])
            # Minimal preprocessing: demean only (let the model learn filtering)
            x = demean(x)
            y = demean(y)
            # Resample each channel to target fs
            if abs(fs - fs_target) > 0.1:
                from scipy import signal as sig
                q = int(round(fs / fs_target))
                x = sig.decimate(x, q, ftype='fir', zero_phase=True)
                y = sig.decimate(y, q, ftype='fir', zero_phase=True)
            seg = np.stack([x, y])
            segments.append(seg)
        except Exception as e:
            print(f"  Skip {row.get('filename','?')}: {e}")
    return segments


def train_denoiser(event, n_epochs=200, lr=0.01, fs=20.0,
                   modal_freqs=None, n_taps=129, device=None,
                   max_files=None, verbose=True):
    """
    Train the denoiser on records from a specific event.

    Parameters
    ----------
    event : str
        Event name.
    n_epochs : int
        Training epochs.
    lr : float
        Learning rate.
    fs : float
        Sampling rate of preprocessed data.
    modal_freqs : list
        Known modal frequencies.
    n_taps : int
        FIR filter length.
    device : str
        'cpu' or 'cuda'.
    max_files : int
        Limit files for testing.

    Returns
    -------
    model : StructuralDenoiser (trained)
    history : dict with loss curves
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if modal_freqs is None:
        modal_freqs = list(MODE_FREQS)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Training denoiser for: {event}")
        print(f"  fs={fs} Hz, n_taps={n_taps}, epochs={n_epochs}")
        print(f"  modal_freqs={modal_freqs}")
        print(f"  device={device}")
        print(f"{'='*60}\n")

    # 1. Load data
    t0 = time.time()
    segments = prepare_dataset(event, fs_target=fs, max_files=max_files)
    if verbose:
        print(f"  Loaded {len(segments)} segments in {time.time()-t0:.1f}s")

    # 2. Create model
    model = StructuralDenoiser(n_taps=n_taps, fs=fs, modal_freqs=modal_freqs)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

    # 3. Training loop
    history = {'loss': [], 'modal': [], 'stat': [], 'smooth': []}

    for epoch in range(n_epochs):
        epoch_losses = {k: 0.0 for k in history}
        n_batch = 0

        for seg in segments:
            # Convert to tensor
            x = torch.from_numpy(seg).float().unsqueeze(0).to(device)  # (1, 2, N)

            # Forward
            x_filtered, mask = model(x)

            # Loss
            loss, components = model.compute_loss(x, x_filtered, mask)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses['loss'] += components['total'].item()
            epoch_losses['modal'] += components['modal'].item()
            epoch_losses['stat'] += components['stat'].item()
            epoch_losses['smooth'] += components['smooth'].item()
            n_batch += 1

        scheduler.step()

        for k in history:
            val = epoch_losses[k] / max(1, n_batch)
            history[k].append(val)

        if verbose and (epoch % 20 == 0 or epoch == n_epochs - 1):
            print(f"  Epoch {epoch:3d}/{n_epochs}: "
                  f"loss={history['loss'][-1]:.6f} "
                  f"modal={history['modal'][-1]:.6f} "
                  f"stat={history['stat'][-1]:.6f} "
                  f"smooth={history['smooth'][-1]:.6f}")

    if verbose:
        print(f"  Training done in {time.time()-t0:.1f}s")

    return model, history


def save_model(model, history, event, output_dir=None):
    """Save trained model and training history."""
    if output_dir is None:
        output_dir = OUTPUT_DIR / "models"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Model weights
    model_path = output_dir / f"denoiser_{event}.pt"
    torch.save({
        'model_state': model.state_dict(),
        'config': {
            'n_taps': model.fir.n_taps,
            'fs': model.fs,
            'modal_freqs': model.modal_freqs,
        }
    }, model_path)

    # Training history
    hist_path = output_dir / f"history_{event}.json"
    with open(hist_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Filter response
    freqs, mask = model.get_filter_response(n_fft=2048)
    resp_path = output_dir / f"filter_response_{event}.npz"
    np.savez(resp_path, freqs=freqs, mask=mask)

    print(f"  Saved: {model_path.name}, {hist_path.name}, {resp_path.name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train AI denoiser")
    parser.add_argument("--event", default="chaba",
                        choices=["ambient", "chaba", "danas", "all"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--n_taps", type=int, default=129)
    parser.add_argument("--max_files", type=int, default=None)
    args = parser.parse_args()

    events = ["ambient", "chaba", "danas"] if args.event == "all" else [args.event]

    for event in events:
        model, history = train_denoiser(
            event, n_epochs=args.epochs, lr=args.lr,
            n_taps=args.n_taps, max_files=args.max_files
        )
        save_model(model, history, event)
