"""
SSI-COV (Covariance-driven Stochastic Subspace Identification)

Implementation for OMA (Operational Modal Analysis) of the Busan Munhyeon-dong
high-rise building. Follows the standard SSI-COV algorithm:
  1. Build block-Toeplitz covariance matrix from output data
  2. SVD to extract observability and controllability matrices
  3. Extract state-space (A, C) for each model order
  4. Eigendecomposition → modal frequencies and damping ratios
  5. Stability criteria across model orders → stabilization diagram

Reference:
  Peeters & De Roeck (1999), "Reference-based stochastic subspace identification
  for output-only modal analysis", Mechanical Systems and Signal Processing.
"""
import numpy as np
from scipy import linalg


def _block_toeplitz_cov(Y, n_lags):
    """
    Build block-Toeplitz covariance matrix from output data Y.

    Parameters
    ----------
    Y : ndarray, shape (n_ch, n_samples)
        Multi-channel output data.
    n_lags : int
        Number of block rows (time lags) in the Toeplitz matrix.

    Returns
    -------
    T : ndarray, shape (n_ch * n_lags, n_ch * n_lags)
        Block-Toeplitz covariance matrix.
    """
    n_ch, N = Y.shape
    # Compute covariance lags R(k) = (1/N) * Y[:, k:] @ Y[:, :N-k].T
    R = np.zeros((2 * n_lags, n_ch, n_ch))
    for k in range(2 * n_lags):
        if k < N:
            R[k] = Y[:, k:] @ Y[:, :N - k].T / (N - k)

    # Assemble block-Toeplitz matrix
    T = np.zeros((n_ch * n_lags, n_ch * n_lags))
    for i in range(n_lags):
        for j in range(n_lags):
            lag = abs(i - j)
            T[i * n_ch:(i + 1) * n_ch, j * n_ch:(j + 1) * n_ch] = R[lag]
    return T


def _extract_modal_params(A, C, fs):
    """
    Extract modal parameters (frequencies, damping, mode shapes) from
    discrete state-space matrices A and C.

    Parameters
    ----------
    A : ndarray, shape (n, n)
        State transition matrix (discrete).
    C : ndarray, shape (n_ch, n)
        Output matrix.
    fs : float
        Sampling frequency.

    Returns
    -------
    freqs : ndarray
        Natural frequencies (Hz).
    damps : ndarray
        Damping ratios.
    modes : ndarray, shape (n_ch, n_modes)
        Mode shapes (complex).
    """
    dt = 1.0 / fs
    eigvals, eigvecs = linalg.eig(A)

    # Filter: keep only eigenvalues inside unit circle (stable)
    # and with positive imaginary part (avoid conjugate duplicates)
    freqs = []
    damps = []
    modes = []

    for i, lam in enumerate(eigvals):
        mag = abs(lam)
        if mag < 1e-10 or mag >= 1.0:
            continue  # unstable or zero

        # Convert discrete eigenvalue to continuous
        mu = np.log(lam) / dt  # continuous eigenvalue

        omega_n = abs(mu)       # natural angular frequency
        if omega_n < 1e-10:
            continue

        freq = omega_n / (2 * np.pi)  # Hz
        zeta = -np.real(mu) / omega_n  # damping ratio

        if freq <= 0 or np.imag(mu) <= 0:
            continue  # skip negative frequencies and conjugates

        # Mode shape
        phi = C @ eigvecs[:, i]

        freqs.append(freq)
        damps.append(zeta)
        modes.append(phi)

    return np.array(freqs), np.array(damps), np.array(modes).T if modes else np.empty((0, 0))


def ssi_cov(Y, fs, order, n_lags=None):
    """
    Run SSI-COV for a single model order.

    Parameters
    ----------
    Y : ndarray, shape (n_ch, n_samples)
        Multi-channel output data (demeaned).
    fs : float
        Sampling frequency (Hz).
    order : int
        Model order (number of states = 2 × number of modes).
    n_lags : int, optional
        Number of block rows. Default: max(2*order, 200) to capture
        low-frequency modes (e.g., 0.2 Hz @ 50 Hz = 250 samples/cycle).

    Returns
    -------
    freqs : ndarray
        Identified natural frequencies (Hz).
    damps : ndarray
        Identified damping ratios.
    modes : ndarray
        Mode shapes.
    """
    n_ch = Y.shape[0]
    if n_lags is None:
        n_lags = max(2 * order, 200)

    # 1. Build block-Toeplitz covariance matrix
    T = _block_toeplitz_cov(Y, n_lags)

    # 2. SVD
    U, S, Vt = linalg.svd(T, full_matrices=False)

    # 3. Truncate to model order
    n = min(order, len(S))
    U1 = U[:, :n]
    S1 = np.diag(np.sqrt(S[:n]))

    # Observability matrix O = U1 @ sqrt(S1)
    O = U1 @ S1

    # 4. Extract A and C from observability matrix
    C = O[:n_ch, :]                    # First block row
    O_up = O[:-n_ch, :]               # O without last block row
    O_down = O[n_ch:, :]              # O without first block row

    # A = pinv(O_up) @ O_down
    A = linalg.lstsq(O_up, O_down)[0]

    # 5. Modal parameters
    freqs, damps, modes = _extract_modal_params(A, C, fs)

    return freqs, damps, modes


def stabilization_diagram_data(Y, fs, orders, n_lags=None,
                                tol_freq=0.02, tol_damp=0.10, tol_mac=0.80,
                                max_damp=0.20, max_freq=None):
    """
    Compute SSI-COV stabilization diagram data across multiple model orders.

    Parameters
    ----------
    Y : ndarray, shape (n_ch, n_samples)
        Output data.
    fs : float
        Sampling frequency.
    orders : list of int
        Model orders to evaluate.
    n_lags : int, optional
        Block rows for Toeplitz matrix.
    tol_freq : float
        Relative frequency tolerance for stability (default 2%).
    tol_damp : float
        Absolute damping tolerance for stability (default 10%).
    tol_mac : float
        MAC threshold for mode shape stability (default 0.80).
    max_damp : float
        Maximum damping ratio to accept (default 20%).
    max_freq : float, optional
        Maximum frequency to include (default: Nyquist/2).

    Returns
    -------
    poles : list of dict
        Each dict has keys: 'freq', 'damp', 'order', 'stable', 'stable_freq',
        'stable_damp', 'stable_mac'.
    """
    if max_freq is None:
        max_freq = fs / 2

    n_ch = Y.shape[0]
    use_mac = (n_ch > 3)  # MAC unreliable with ≤3 channels

    # Demean
    Y = Y - Y.mean(axis=1, keepdims=True)

    prev_freqs = np.array([])
    prev_damps = np.array([])
    prev_modes = None

    poles = []

    for order in sorted(orders):
        try:
            freqs, damps, modes = ssi_cov(Y, fs, order, n_lags)
        except Exception:
            continue

        for i in range(len(freqs)):
            f = freqs[i]
            z = damps[i]

            # Basic physical filter
            if f <= 0 or f > max_freq or z < 0 or z > max_damp:
                continue

            pole = {
                'freq': float(f),
                'damp': float(z),
                'order': order,
                'stable': False,
                'stable_freq': False,
                'stable_damp': False,
                'stable_mac': False,
            }

            # Check stability vs previous order
            if len(prev_freqs) > 0:
                # Find closest previous pole by frequency
                diffs = np.abs(prev_freqs - f)
                j = np.argmin(diffs)
                rel_df = diffs[j] / f if f > 0 else 1.0
                abs_dz = abs(prev_damps[j] - z)

                pole['stable_freq'] = (rel_df < tol_freq)
                pole['stable_damp'] = (abs_dz < tol_damp)

                # MAC (only meaningful with >3 channels)
                if use_mac and prev_modes is not None and modes.shape[1] > 0 and prev_modes.shape[1] > 0:
                    phi_curr = modes[:, i] if i < modes.shape[1] else None
                    phi_prev = prev_modes[:, j] if j < prev_modes.shape[1] else None
                    if phi_curr is not None and phi_prev is not None:
                        mac_val = abs(np.vdot(phi_curr, phi_prev)) ** 2 / (
                            np.vdot(phi_curr, phi_curr).real *
                            np.vdot(phi_prev, phi_prev).real + 1e-30
                        )
                        pole['stable_mac'] = (mac_val > tol_mac)
                    else:
                        pole['stable_mac'] = False
                else:
                    # For ≤3 channels: MAC not used, stability = freq + damp
                    pole['stable_mac'] = True

                pole['stable'] = (pole['stable_freq'] and
                                  pole['stable_damp'] and
                                  pole['stable_mac'])

            poles.append(pole)

        prev_freqs = freqs
        prev_damps = damps
        prev_modes = modes

    return poles
