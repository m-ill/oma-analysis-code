"""
NExT-ERA (Natural Excitation Technique + Eigensystem Realization Algorithm)

Output-only modal identification combining:
  1. NExT: Estimate free-decay responses from cross-correlation functions
  2. ERA: System realization from Hankel matrix of correlation sequences

Reference:
  James, Carne, & Lauffer (1993), "The Natural Excitation Technique (NExT)
  for Modal Parameter Extraction from Operating Wind Turbines", SAND92-1666.
"""
import numpy as np
from scipy import linalg


def compute_correlation(Y, max_lag):
    """
    Compute output auto/cross-correlation functions using NExT.

    For white-noise excited systems, the cross-correlation function
    is proportional to the free-decay response (impulse response).

    Parameters
    ----------
    Y : ndarray, shape (n_ch, n_samples)
        Multi-channel output data (should be demeaned).
    max_lag : int
        Maximum lag (number of samples).

    Returns
    -------
    R : ndarray, shape (n_ch, max_lag + 1)
        Auto-correlation for each channel (index 0 = zero lag).
        For cross-correlations, use the first channel as reference.
    """
    n_ch, N = Y.shape
    Y = Y - Y.mean(axis=1, keepdims=True)

    max_lag = min(max_lag, N - 1)
    R = np.zeros((n_ch, max_lag + 1))

    # Reference channel = channel 0
    ref = Y[0, :]
    for ch in range(n_ch):
        for lag in range(max_lag + 1):
            if lag == 0:
                R[ch, lag] = np.dot(Y[ch, :], ref) / N
            else:
                R[ch, lag] = np.dot(Y[ch, lag:], ref[:N - lag]) / (N - lag)

    return R


def _compute_correlation_fast(Y, max_lag):
    """
    Fast correlation computation using FFT (for large datasets).
    """
    n_ch, N = Y.shape
    Y = Y - Y.mean(axis=1, keepdims=True)
    max_lag = min(max_lag, N - 1)

    # FFT-based correlation (reference = channel 0)
    nfft = 2 ** int(np.ceil(np.log2(2 * N - 1)))
    ref_fft = np.fft.rfft(Y[0, :], n=nfft)

    R = np.zeros((n_ch, max_lag + 1))
    for ch in range(n_ch):
        ch_fft = np.fft.rfft(Y[ch, :], n=nfft)
        corr_full = np.fft.irfft(ch_fft * np.conj(ref_fft), n=nfft)
        # Positive lags only, normalize
        for lag in range(max_lag + 1):
            R[ch, lag] = corr_full[lag] / (N - lag)

    return R


def next_era(Y, fs, order, max_lag=None):
    """
    NExT-ERA modal identification.

    Parameters
    ----------
    Y : ndarray, shape (n_ch, n_samples)
        Multi-channel output data.
    fs : float
        Sampling frequency (Hz).
    order : int
        System order (number of states).
    max_lag : int, optional
        Maximum correlation lag. Default: min(N//4, 2000).

    Returns
    -------
    freqs : ndarray
        Identified natural frequencies (Hz).
    damps : ndarray
        Identified damping ratios.
    modes : ndarray, shape (n_ch, n_modes)
        Mode shapes.
    """
    n_ch, N = Y.shape
    Y = Y - Y.mean(axis=1, keepdims=True)

    if max_lag is None:
        max_lag = min(N // 4, 2000)

    # 1. Compute correlation functions (NExT)
    if N > 50000:
        R = _compute_correlation_fast(Y, max_lag)
    else:
        R = compute_correlation(Y, max_lag)

    # 2. Build block-Hankel matrix from correlation sequences
    # Use half the lags for rows and half for columns
    p = max_lag // 3          # block rows
    q = max_lag // 3          # block columns
    p = min(p, 500)           # Cap for memory
    q = min(q, 500)

    H0 = np.zeros((n_ch * p, q))   # H(0)
    H1 = np.zeros((n_ch * p, q))   # H(1)

    for i in range(p):
        for j in range(q):
            lag0 = i + j
            lag1 = i + j + 1
            if lag0 < R.shape[1]:
                # Use reference channel correlation as scalar Markov parameter
                H0[i * n_ch:(i + 1) * n_ch, j] = R[:, lag0]
            if lag1 < R.shape[1]:
                H1[i * n_ch:(i + 1) * n_ch, j] = R[:, lag1]

    # 3. SVD of H0
    U, S, Vt = linalg.svd(H0, full_matrices=False)

    # Truncate to model order
    n = min(order, len(S), np.sum(S > S[0] * 1e-8))
    if n < 2:
        return np.array([]), np.array([]), np.empty((n_ch, 0))

    U1 = U[:, :n]
    S1 = np.diag(np.sqrt(S[:n]))
    S1_inv = np.diag(1.0 / np.sqrt(S[:n] + 1e-30))
    V1 = Vt[:n, :]

    # 4. Extract state-space matrices
    # O = U1 @ S1 (observability)
    # Gamma = S1 @ V1 (controllability)
    O = U1 @ S1

    # A = S1_inv @ U1.T @ H1 @ V1.T @ S1_inv
    A = S1_inv @ U1.T @ H1 @ V1.T @ S1_inv
    C = O[:n_ch, :]  # First block row of observability

    # 5. Eigendecomposition → modal parameters
    dt = 1.0 / fs
    eigvals, eigvecs = linalg.eig(A)

    freqs = []
    damps = []
    modes = []

    for i, lam in enumerate(eigvals):
        mag = abs(lam)
        if mag < 1e-10 or mag >= 1.0:
            continue

        mu = np.log(lam) / dt  # Continuous eigenvalue
        omega_n = abs(mu)
        if omega_n < 1e-10:
            continue

        freq = omega_n / (2 * np.pi)
        zeta = -np.real(mu) / omega_n

        # Keep only positive-frequency, physically reasonable modes
        if freq <= 0 or np.imag(mu) <= 0:
            continue
        if zeta < 0 or zeta > 0.20:  # Damping sanity check
            continue

        phi = C @ eigvecs[:, i]
        freqs.append(freq)
        damps.append(zeta)
        modes.append(phi)

    freqs = np.array(freqs)
    damps = np.array(damps)
    modes = np.array(modes).T if modes else np.empty((n_ch, 0))

    # Sort by frequency
    if len(freqs) > 0:
        idx = np.argsort(freqs)
        freqs = freqs[idx]
        damps = damps[idx]
        modes = modes[:, idx]

    return freqs, damps, modes
