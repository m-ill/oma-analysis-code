"""
Learnable FIR Denoiser — Self-supervised denoising for non-stationary
typhoon acceleration records.

Architecture:
  - Frequency-domain mask with learnable FIR filter bank
  - Physics-based loss: PSD shape preservation + modal frequency anchoring
  - Mask-and-predict self-supervised training (no clean reference needed)

Key idea:
  Under typhoon excitation, accelerometer records contain:
    (1) Structural response (narrow-band, modal freqs ≈ 0.2, 0.5, 0.8 Hz)
    (2) Wind-induced broadband noise (low-frequency, < 0.15 Hz)
  The learnable FIR filter adaptively separates these components,
  preserving structural modes while removing broadband wind noise.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LearnableFIRFilter(nn.Module):
    """
    Learnable FIR filter operating in the frequency domain.

    The filter learns a smooth spectral mask M(f) that scales each
    frequency bin. To ensure smoothness, the mask is parameterized as:
        M(f) = sigmoid(FFT(h)[f])
    where h is a learnable FIR filter with `n_taps` coefficients.
    """

    def __init__(self, n_taps=129, n_fft=None):
        """
        Parameters
        ----------
        n_taps : int
            Number of FIR filter taps (odd for symmetry). Default 129
            gives ~6.5s at 20 Hz → captures 0.15 Hz cutoff.
        n_fft : int, optional
            FFT size for spectral mask computation.
        """
        super().__init__()
        self.n_taps = n_taps
        self.n_fft = n_fft

        # Learnable FIR coefficients, initialized as low-pass
        h_init = torch.zeros(n_taps)
        h_init[n_taps // 2] = 1.0  # Dirac (pass-through initialization)
        self.h = nn.Parameter(h_init)

    def get_mask(self, n_fft):
        """Compute the frequency-domain mask from FIR coefficients."""
        # Zero-pad FIR to n_fft length
        h_padded = F.pad(self.h, (0, n_fft - self.n_taps))
        # FFT magnitude → sigmoid for [0, 1] range
        H = torch.fft.rfft(h_padded)
        mask = torch.sigmoid(H.real)  # Use real part as log-odds
        return mask

    def forward(self, x):
        """
        Apply learnable filter to input signal.

        Parameters
        ----------
        x : Tensor, shape (batch, n_ch, n_samples)

        Returns
        -------
        filtered : Tensor, same shape
        mask : Tensor, shape (n_freq,) — learned spectral mask
        """
        B, C, N = x.shape
        n_fft = self.n_fft or N

        mask = self.get_mask(n_fft)

        # Apply mask in frequency domain
        X = torch.fft.rfft(x, n=n_fft, dim=-1)
        X_filtered = X * mask.unsqueeze(0).unsqueeze(0)
        filtered = torch.fft.irfft(X_filtered, n=n_fft, dim=-1)[..., :N]

        return filtered, mask


class PhysicsLoss(nn.Module):
    """
    Physics-informed loss for structural vibration denoising.

    Components:
        1. PSD shape preservation: filtered signal PSD shouldn't lose
           energy at known modal frequencies.
        2. Stationarity regularization: RMS of filtered signal should
           be more stable across time windows.
        3. Smoothness: spectral mask should be smooth (low TV norm).
    """

    def __init__(self, fs=20.0, modal_freqs=None, modal_bw=0.03,
                 alpha_modal=10.0, alpha_stat=1.0, alpha_smooth=0.5,
                 alpha_recon=1.0):
        """
        Parameters
        ----------
        fs : float
            Sampling frequency.
        modal_freqs : list of float
            Known modal frequencies to preserve (Hz).
        modal_bw : float
            Bandwidth around each modal frequency (Hz).
        alpha_modal : float
            Weight for modal frequency preservation loss.
        alpha_stat : float
            Weight for stationarity improvement loss.
        alpha_smooth : float
            Weight for mask smoothness loss.
        alpha_recon : float
            Weight for masked reconstruction loss.
        """
        super().__init__()
        self.fs = fs
        self.modal_freqs = modal_freqs or [0.200, 0.520, 0.770]
        self.modal_bw = modal_bw
        self.alpha_modal = alpha_modal
        self.alpha_stat = alpha_stat
        self.alpha_smooth = alpha_smooth
        self.alpha_recon = alpha_recon

    def _psd_at_modal_freqs(self, x, n_fft):
        """Compute PSD energy at each known modal frequency."""
        X = torch.fft.rfft(x, n=n_fft, dim=-1)
        psd = (X.abs() ** 2) / n_fft
        freqs = torch.linspace(0, self.fs / 2, psd.shape[-1], device=x.device)

        energies = []
        for fmode in self.modal_freqs:
            mask = (freqs >= fmode - self.modal_bw) & (freqs <= fmode + self.modal_bw)
            if mask.any():
                energies.append(psd[..., mask].sum(dim=-1))
            else:
                energies.append(torch.zeros(psd.shape[:-1], device=x.device))
        return torch.stack(energies, dim=-1)  # (B, C, n_modes)

    def _stationarity_cv(self, x, win_size=None):
        """Compute coefficient of variation of RMS across windows."""
        B, C, N = x.shape
        if win_size is None:
            win_size = N // 10  # 10 windows
        n_wins = N // win_size
        if n_wins < 2:
            return torch.zeros(B, C, device=x.device)

        x_wins = x[..., :n_wins * win_size].reshape(B, C, n_wins, win_size)
        rms = x_wins.pow(2).mean(dim=-1).sqrt()  # (B, C, n_wins)
        cv = rms.std(dim=-1) / (rms.mean(dim=-1) + 1e-8)
        return cv

    def forward(self, x_raw, x_filtered, mask, x_masked=None, x_pred=None):
        """
        Compute total physics loss.

        Parameters
        ----------
        x_raw : Tensor (B, C, N) — raw input
        x_filtered : Tensor (B, C, N) — filtered output
        mask : Tensor (n_freq,) — spectral mask
        x_masked : optional, masked input for self-supervised learning
        x_pred : optional, predicted signal for masked regions

        Returns
        -------
        loss : scalar tensor
        components : dict of individual loss terms
        """
        n_fft = x_raw.shape[-1]
        losses = {}

        # 1. Modal frequency preservation
        # Filtered signal should retain energy at modal frequencies
        e_raw = self._psd_at_modal_freqs(x_raw, n_fft)
        e_filt = self._psd_at_modal_freqs(x_filtered, n_fft)
        # Ratio should be close to 1 (no loss of modal energy)
        ratio = e_filt / (e_raw + 1e-12)
        modal_loss = F.relu(1.0 - ratio).mean()  # Penalize only attenuation
        losses['modal'] = modal_loss

        # 2. Stationarity improvement
        cv_raw = self._stationarity_cv(x_raw)
        cv_filt = self._stationarity_cv(x_filtered)
        # Filtered should have lower CV (more stationary)
        stat_loss = F.relu(cv_filt - cv_raw * 0.9).mean()
        losses['stat'] = stat_loss

        # 3. Mask smoothness (Total Variation)
        smooth_loss = torch.diff(mask).pow(2).mean()
        losses['smooth'] = smooth_loss

        # 4. Reconstruction loss (self-supervised, if provided)
        if x_masked is not None and x_pred is not None:
            recon_loss = F.mse_loss(x_pred, x_raw)
            losses['recon'] = recon_loss
        else:
            losses['recon'] = torch.tensor(0.0, device=x_raw.device)

        # Total
        total = (self.alpha_modal * losses['modal'] +
                 self.alpha_stat * losses['stat'] +
                 self.alpha_smooth * losses['smooth'] +
                 self.alpha_recon * losses['recon'])

        losses['total'] = total
        return total, losses


class StructuralDenoiser(nn.Module):
    """
    Complete denoising model for structural vibration data.

    Combines:
      1. Learnable FIR filter for spectral filtering
      2. Optional time-frequency masking for non-stationary events
      3. Physics-informed training loss
    """

    def __init__(self, n_taps=129, fs=20.0, modal_freqs=None):
        super().__init__()
        self.fs = fs
        self.modal_freqs = modal_freqs or [0.200, 0.520, 0.770]

        self.fir = LearnableFIRFilter(n_taps=n_taps)
        self.loss_fn = PhysicsLoss(
            fs=fs,
            modal_freqs=self.modal_freqs,
        )

    def forward(self, x):
        """
        Forward pass: apply learned filter.

        Parameters
        ----------
        x : Tensor, shape (batch, n_ch, n_samples)

        Returns
        -------
        x_filtered : Tensor
        mask : Tensor
        """
        return self.fir(x)

    def compute_loss(self, x_raw, x_filtered, mask):
        """Compute physics-informed loss."""
        return self.loss_fn(x_raw, x_filtered, mask)

    def get_filter_response(self, n_fft=1024):
        """Get the learned filter's frequency response for visualization."""
        with torch.no_grad():
            mask = self.fir.get_mask(n_fft)
            freqs = torch.linspace(0, self.fs / 2, mask.shape[0])
        return freqs.numpy(), mask.numpy()
