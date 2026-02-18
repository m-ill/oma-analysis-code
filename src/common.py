# common.py
"""
Common utilities for AI denoising pipeline.
Focused on TXT-based data (상시/차바/다나스) with proper preprocessing.
All paths resolve relative to the ai_denoising/ root.
"""
import re
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import signal

# ============================================================================
# Configuration — Paths resolve to actual data locations
# ============================================================================
_SCRIPT_DIR = Path(__file__).resolve().parent           # src/
_PROJECT_ROOT = _SCRIPT_DIR.parent                      # repro_package/
DATA_ROOT   = _PROJECT_ROOT / "data" / "raw"            # Raw data (ambient/chaba/danas)
OUTPUT_DIR  = _PROJECT_ROOT / "results"                 # Output results + models
DATA_INDEX  = _PROJECT_ROOT / "data" / "01_metadata"    # CSV index/metadata

# Reference modal frequencies from paper (Table 2)
F1_X_REF = 0.199  # Hz (X-direction 1st mode, ambient)
F1_Y_REF = 0.187  # Hz (Y-direction 1st mode, ambient)
F2_REF = 0.52     # Hz (2nd mode approx)
F3_REF = 0.77     # Hz (3rd mode approx)
MODE_FREQS = [0.2, 0.52, 0.77]  # Mode reference list

# Event folders (mapped to local 00_raw/ subfolders)
EVENTS = {
    "ambient": "ambient",
    "chaba": "chaba",
    "danas": "danas",
}

# ============================================================================
# File Parsing
# ============================================================================
FNAME_RE = re.compile(r"AccData_(\d{2})-([A-Za-z]{3})-(\d{4})_(\d{2})h(\d{2})m(\d{2})s\.txt", re.I)

def parse_dt_from_filename(name: str) -> datetime:
    """Parse datetime from AccData filename."""
    m = FNAME_RE.search(name)
    if not m:
        raise ValueError(f"Cannot parse filename: {name}")
    dd, mon, yyyy, hh, mm, ss = m.groups()
    mon_map = {"Jan":1,"Feb":2,"Mar":3,"Apr":4,"May":5,"Jun":6,
               "Jul":7,"Aug":8,"Sep":9,"Oct":10,"Nov":11,"Dec":12}
    return datetime(int(yyyy), mon_map[mon], int(dd), int(hh), int(mm), int(ss))

def read_txt_file(path, max_rows=None):
    """Read AccData TXT file. Returns t, x, y, fs."""
    path = Path(path)
    arr = np.loadtxt(path, max_rows=max_rows) if max_rows else np.loadtxt(path)
    t = arr[:, 0]
    x = arr[:, 1]
    y = arr[:, 2]
    dt = np.median(np.diff(t[:1000]))
    fs = 1.0 / dt
    return t, x, y, fs

# ============================================================================
# Signal Processing (Safe implementations using SOS)
# ============================================================================
def demean(x):
    """Remove DC offset."""
    return x - np.mean(x)

def detrend_signal(x):
    """Linear detrend."""
    return signal.detrend(x, type='linear')

def butter_sos(cut, fs, btype, order=4):
    """Create Butterworth SOS filter."""
    nyq = 0.5 * fs
    if isinstance(cut, (list, tuple)):
        Wn = [c / nyq for c in cut]
    else:
        Wn = cut / nyq
    if np.any(np.array(Wn) >= 1.0):
        return None  # Skip filter if cutoff >= Nyquist
    return signal.butter(order, Wn, btype=btype, output='sos')

def lowpass_filter(x, fs, fc, order=4):
    """Zero-phase lowpass filter."""
    sos = butter_sos(fc, fs, 'low', order)
    if sos is None:
        return x
    return signal.sosfiltfilt(sos, x)

def bandpass_filter(x, fs, flo, fhi, order=4):
    """Zero-phase bandpass filter."""
    sos = butter_sos((flo, fhi), fs, 'bandpass', order)
    if sos is None:
        return x
    return signal.sosfiltfilt(sos, x)

def qc_resample(x, fs_in, fs_out=20):
    """Full QC pipeline: demean -> anti-alias LPF -> downsample -> bandpass."""
    x = demean(x)
    # Anti-alias LPF
    x = lowpass_filter(x, fs_in, fs_out / 2.5, order=4)
    # Downsample
    q = int(round(fs_in / fs_out))
    x = signal.decimate(x, q, ftype='fir', zero_phase=True)
    fs = fs_in / q
    # Bandpass (modal band)
    x = bandpass_filter(x, fs, 0.05, 2.0, order=4)
    return x, fs

# ============================================================================
# PSD and FDD
# ============================================================================
def psd_welch(x, fs, nperseg=8192):
    """Welch PSD with high resolution."""
    nperseg = min(len(x), nperseg)
    f, Pxx = signal.welch(x, fs, window='hann', nperseg=nperseg, detrend='constant')
    return f, Pxx

def fdd_first_sv(x, y, fs, nperseg=8192):
    """FDD: Compute 1st singular value from 2-channel CSD."""
    nperseg = min(len(x), nperseg)
    f, Sxx = signal.csd(x, x, fs, window='hann', nperseg=nperseg, detrend='constant')
    _, Syy = signal.csd(y, y, fs, window='hann', nperseg=nperseg, detrend='constant')
    _, Sxy = signal.csd(x, y, fs, window='hann', nperseg=nperseg, detrend='constant')
    
    sv1 = np.zeros(len(f))
    for i in range(len(f)):
        S = np.array([[Sxx[i], Sxy[i]], [np.conj(Sxy[i]), Syy[i]]])
        s = np.linalg.svd(S, compute_uv=False)
        sv1[i] = np.real(s[0])
    return f, sv1

def pick_peak(f, P, fmin, fmax):
    """Pick peak frequency in band."""
    mask = (f >= fmin) & (f <= fmax)
    if not mask.any():
        return np.nan
    return f[mask][np.argmax(P[mask])]

# ============================================================================
# Stationarity and Selection
# ============================================================================
def rms_bandlimited(x, fs, flo=0.05, fhi=2.0):
    """RMS of bandpass-filtered signal (wind score)."""
    x_bp = bandpass_filter(x, fs, flo, fhi)
    return float(np.sqrt(np.mean(x_bp**2)))

def stationarity_score(x, fs, subwin_sec=30.0):
    """CV of RMS across subwindows (lower = more stationary)."""
    L = int(subwin_sec * fs)
    n = len(x)
    rms_list = []
    for i in range(0, n - L + 1, L):
        seg = x[i:i+L]
        rms_list.append(np.sqrt(np.mean(seg**2)))
    if len(rms_list) < 2:
        return 0.1
    rms = np.array(rms_list)
    return float(np.std(rms) / (np.mean(rms) + 1e-10))

# ============================================================================
# Data Loading Helpers
# ============================================================================
def load_inventory():
    """Load the TXT inventory CSV with local path remapping."""
    path = DATA_INDEX / "inventory_txt.csv"
    if not path.exists():
        raise FileNotFoundError(f"inventory_txt.csv not found: {path}")
    df = pd.read_csv(path)
    df["dt_start"] = pd.to_datetime(df["dt_start"])
    
    # Remap network paths → local paths
    # Original: \\aiheob\...\상시계측 130831\AccData_xxx.txt
    # Local:    ai_denoising/00_raw/ambient/AccData_xxx.txt
    _FOLDER_MAP = {
        "상시계측 130831": "ambient",
        "태풍 차바 161004": "chaba",
        "태풍다나스 131017": "danas",
    }
    def _remap(row):
        event_folder = _FOLDER_MAP.get(row.get("folder", ""), "")
        if event_folder and "filename" in row:
            return str(DATA_ROOT / event_folder / row["filename"])
        return row.get("path", "")
    
    df["path"] = df.apply(_remap, axis=1)
    
    # Compute wind score: RMS represents vibration amplitude.
    # Higher RMS in typhoon records → stronger wind excitation.
    # rms_lf_x/y stored as empty in CSV; use rms_x/rms_y instead.
    for col_pair in [("rms_x", "rms_y"), ("rms_lf_x", "rms_lf_y")]:
        if col_pair[0] in df.columns and df[col_pair[0]].notna().any():
            df["wind_score"] = df[col_pair[0]].fillna(0) + df[col_pair[1]].fillna(0)
            break
    else:
        df["wind_score"] = 0.0
    return df

def get_best_window(df_event, n_files=12, maximize=True):
    """Select best 2-hour window (12 files) by wind score."""
    df = df_event.sort_values("dt_start").reset_index(drop=True)
    if len(df) < n_files:
        return df
    
    best_start = 0
    best_score = -np.inf if maximize else np.inf
    
    for i in range(len(df) - n_files + 1):
        score = df.loc[i:i+n_files-1, "wind_score"].mean()
        if (maximize and score > best_score) or (not maximize and score < best_score):
            best_score = score
            best_start = i
    
    return df.iloc[best_start:best_start+n_files]

def get_representative_file(df_event, maximize=True):
    """Get single representative file by wind score."""
    df = df_event.dropna(subset=["wind_score"])
    if df.empty:
        return df_event.iloc[len(df_event)//2]  # Fallback to middle file
    if maximize:
        return df.loc[df["wind_score"].idxmax()]
    else:
        return df.loc[df["wind_score"].idxmin()]
