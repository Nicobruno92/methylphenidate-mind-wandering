"""
extract_features.py
===================
Extracts EDA, Respiration and ECG features from physiologically-validated epochs.

Pipeline
--------
1. For each subject / session / task:
   a. Check session-level validation log → process only signals marked "good".
   b. Load the raw .fif file and crop it (2nd event → 2nd-to-last event),
      matching the procedure used in validating_physio.py.
   c. Decompose EDA at session level with NeuroKit2 → SCL (tonic), SCR (phasic).
   d. Process RESP at session level → cleaned signal + instantaneous rate.
   e. [NEW] Process ECG at session level → custom preprocessing + NeuroKit2
      peak detection → ECG_Rate, RR intervals, sliding-window HRV timeseries.
2. After session-level processing, save the FULL session time-series
   (cleaned signals + continuous derived metrics) to
   `<output_dir>/session_timeseries/sub-{S}_ses-{X}_task-{T}_timeseries.csv`.
   This lets downstream plotters crop epochs at any window without
   re-running feature extraction.
3. Iterate over epochs in the epoch-level validation log:
   a. Keep only epochs marked "good" for each signal.
   b. Extract the window [onset − window_sec, onset].
   c. Build two DataFrames:
        • features_timeseries.csv  – one row per sample per epoch
        • features_aggregated.csv  – one row per epoch with summary stats

Output columns always include: subject, session, task, probe_id,
attention, content, confidence, immersion.

The script writes pseudo-BIDS outputs under data/features/:
    data/features/sub-XX/ses-Y/peripheral/
      sub-XX_ses-Y_task-T_desc-aggregated_features.tsv
      sub-XX_ses-Y_task-T_desc-timeseries_features.tsv
      sub-XX_ses-Y_task-T_desc-session_timeseries.tsv

Usage
-----
python extract_features.py \\
    --window_sec 12 \\
    --base_dir results --features_root data/features
"""

import argparse
import os
import json
import warnings
import traceback
import numpy as np
import pandas as pd
import mne
import neurokit2 as nk
from scipy.signal import iirnotch, butter, filtfilt, savgol_filter, welch, resample_poly
from scipy.interpolate import interp1d
from fractions import Fraction

warnings.filterwarnings("ignore", category=RuntimeWarning)
mne.set_log_level("ERROR")

# ── project root ──────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))


# cvxEDA: handle both the canonical naming (`cvxEDA.cvxEDA`) and the
# lowercase PyPI package (`cvxeda.cvxEDA`). Requires `cvxopt` at runtime.
def _import_cvxeda():
    try:
        from cvxEDA import cvxEDA as fn
        return fn
    except ImportError:
        pass
    try:
        from cvxeda import cvxEDA as fn
        return fn
    except ImportError:
        return None


_CVXEDA_FN = _import_cvxeda()

_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract EDA, Respiration and ECG features from validated epochs."
    )
    p.add_argument(
        "--window_sec", type=float, default=12.0,
        help="Segundos previos al probe a recortar. Default: 12."
    )
    p.add_argument(
        "--base_dir", type=str, default=os.path.join(project_root, "results"),
        help="Directorio base con datos de sujetos. Default: results"
    )
    p.add_argument(
        "--features_root", type=str, default=os.path.join(project_root, "data", "features"),
        help="Raíz pseudo-BIDS para features. Default: data/features"
    )
    p.add_argument(
        "--rrv_window_sec", type=float, default=30.0,
        help="Ventana deslizante (s) para RRV continuo. Default: 30.")
    p.add_argument(
        "--hrv_window_sec", type=float, default=30.0,
        help="Ventana deslizante (s) para HRV continuo. Default: 30.")
    p.add_argument(
        "--smna_auc_window_sec", type=float, default=10.0,
        help="Ventana deslizante causal (s) para AUC-SMNA continuo. Default: 10.")
    p.add_argument(
        "--smna_cvxeda_sfreq", type=float, default=8.0,
        help="Rate (Hz) usado para resolver cvxEDA. La EDA se decima a esta "
             "tasa antes de la QP y SMNA se re-interpola al rate original. "
             "Sin esto la QP es prohibitiva en sesiones largas. Default: 8.")
    p.add_argument(
        "--subjects", nargs="+", default=None,
        help="Subset de sujetos a procesar (e.g. --subjects 02 42). "
             "Por defecto procesa todos los sujetos del validation log.")
    return p.parse_args()


# ════════════════════════════════════════════════════════════════════════════
# I/O helpers
# ════════════════════════════════════════════════════════════════════════════

def load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"subjects": {}}


# ════════════════════════════════════════════════════════════════════════════
# EDA processing
# ════════════════════════════════════════════════════════════════════════════

def extract_eda_components(eda_raw: np.ndarray, sfreq: float) -> dict | None:
    """
    Limpieza y descomposición (tónico/fásico) de la señal EDA usando NeuroKit2.
    """
    try:
        eda_clean = nk.eda_clean(eda_raw, sampling_rate=int(sfreq))
        eda_phasic = nk.eda_phasic(eda_clean, sampling_rate=int(sfreq))

        print("    NeuroKit: Descomposición EDA exitosa. ✓")

        return {
            "eda_clean": eda_clean,
            "scl": eda_phasic["EDA_Tonic"].values,
            "scr": eda_phasic["EDA_Phasic"].values,
        }
    except Exception as exc:
        print(f"    [ERROR] EDA decomposition failed: {exc}")
        return None


def extract_smna_cvxeda(
    eda_clean: np.ndarray,
    sfreq: float,
    target_sfreq: float = 8.0,
) -> np.ndarray | None:
    """
    Deconvolutive SMNA (Sudomotor Nerve Activity) extraction with cvxEDA
    (Greco et al. 2016). Returns the SMNA driver re-interpolated to the
    original sampling grid.

    The cvxEDA QP scales with the signal length and becomes prohibitive on
    long high-rate recordings (e.g. >10⁵ samples). We resample EDA to
    `target_sfreq` (default 8 Hz) via polyphase filtering before solving,
    then linearly interpolate the SMNA driver back to `sfreq`. EDA has no
    information above a few Hz so this is lossless in practice; trapezoidal
    AUC over the upsampled SMNA matches the AUC of the low-rate SMNA.
    """
    if _CVXEDA_FN is None:
        print("    [WARN] cvxEDA no instalado — SMNA omitido. "
              "Instalar con: pip install cvxopt && colocar cvxEDA.py en el path.")
        return None
    try:
        y = np.asarray(eda_clean, dtype=float)
        n_orig = y.size

        # Polyphase resampling sfreq → ~target_sfreq via rational ratio.
        frac = (Fraction(target_sfreq).limit_denominator(10_000)
                / Fraction(int(round(sfreq))).limit_denominator(10_000))
        up, down = frac.numerator, frac.denominator
        if target_sfreq < sfreq and down > up:
            y_ds = resample_poly(y, up, down)
            sfreq_ds = sfreq * up / down
        else:
            y_ds = y
            sfreq_ds = sfreq

        std = float(np.std(y_ds))
        if not np.isfinite(std) or std == 0:
            return None
        y_ds = (y_ds - float(np.mean(y_ds))) / std
        # cvxEDA returns a generator expression `(r, p, t, l, d, e, obj)`
        # in the reference implementation, so unpack it explicitly.
        r, p_ds, t_drv, l, d, e, obj = _CVXEDA_FN(y_ds, 1.0 / float(sfreq_ds))
        p_ds = np.asarray(p_ds, dtype=float).ravel()

        if sfreq_ds != sfreq:
            t_ds   = np.arange(p_ds.size) / sfreq_ds
            t_orig = np.arange(n_orig)    / sfreq
            p = np.interp(t_orig, t_ds, p_ds, left=0.0, right=0.0)
        else:
            p = p_ds

        print(f"    cvxEDA: SMNA extraído "
              f"({sfreq:.0f} Hz → {sfreq_ds:.2f} Hz para QP, {p_ds.size:,} pts). ✓")
        return p
    except Exception as exc:
        print(f"    [ERROR] cvxEDA SMNA extraction failed: {exc}")
        return None


def rolling_auc_causal(signal: np.ndarray, sfreq: float, window_sec: float) -> np.ndarray:
    """
    AUC trapezoidal sobre una ventana causal [t - window_sec, t] para cada
    muestra t. Devuelve NaN en las muestras donde la ventana se sale por
    la izquierda. Vectorizado vía suma acumulada del integrando trapezoidal.
    """
    sig = np.asarray(signal, dtype=float)
    n = sig.size
    out = np.full(n, np.nan, dtype=float)
    if n < 2:
        return out

    dx = 1.0 / float(sfreq)
    W = max(1, int(round(window_sec * sfreq)))
    if W >= n:
        return out

    # Cumulative trapezoidal integral: F[i] = ∫_0^{i·dx} signal dt
    trap = 0.5 * (sig[:-1] + sig[1:]) * dx
    F = np.concatenate(([0.0], np.cumsum(trap)))  # length n
    out[W:] = F[W:] - F[:-W]
    return out


# ════════════════════════════════════════════════════════════════════════════
# Respiration processing
# ════════════════════════════════════════════════════════════════════════════

def process_resp_session(resp_raw: np.ndarray, sfreq: float) -> dict | None:
    """
    Clean and process full-session respiration signal.

    Returns
    -------
    dict with keys:
        resp_clean : cleaned signal (same length as input)
        processed  : full neurokit2 DataFrame (contains RSP_Rate, RSP_Peaks …)
        info       : neurokit2 info dict
    """
    try:
        resp_clean       = nk.rsp_clean(resp_raw, sampling_rate=int(sfreq))
        processed, info  = nk.rsp_process(resp_clean, sampling_rate=int(sfreq))
        return {"resp_clean": resp_clean, "processed": processed, "info": info}
    except Exception as exc:
        print(f"    [ERROR] RESP processing failed: {exc}")
        return None


def compute_rrv_epoch(
    processed_df: pd.DataFrame,
    sfreq: float,
    start_idx: int,
    end_idx: int,
) -> dict:
    """
    Compute Respiration Rate Variability (RRV) metrics from the peaks
    inside [start_idx, end_idx].  Returns an empty dict if < 3 peaks.
    """
    mini = processed_df.iloc[start_idx:end_idx].reset_index(drop=True)

    n_peaks = int(mini["RSP_Peaks"].sum()) if "RSP_Peaks" in mini.columns else 0
    if n_peaks < 3:
        return {}

    try:
        rrv = nk.rsp_rrv(mini, sampling_rate=int(sfreq), show=False)
        return {f"rrv_{k}": float(v) for k, v in rrv.iloc[0].items()}
    except Exception:
        return {}


def compute_rrv_timeseries(
    processed_df: pd.DataFrame,
    sfreq: float,
    window_sec: float = 30.0,
) -> np.ndarray | None:
    """
    RMSSD de intervalos inter-respiratorios con ventana deslizante centrada
    en el tiempo de cada IBI → interpolado de vuelta a la grilla de muestras.
    """
    if "RSP_Peaks" not in processed_df.columns:
        return None
    peak_idx = np.where(processed_df["RSP_Peaks"].values == 1)[0]
    if len(peak_idx) < 4:
        return None

    peak_times = peak_idx / sfreq
    ibis       = np.diff(peak_times)
    ibi_times  = (peak_times[:-1] + peak_times[1:]) / 2.0

    rmssd_vals  = []
    rmssd_times = []

    for t_center in ibi_times:
        mask = (ibi_times >= t_center - window_sec) & (ibi_times <= t_center)
        win  = ibis[mask]
        if len(win) < 3:
            continue
        rmssd_vals.append(np.sqrt(np.mean(np.diff(win) ** 2)))
        rmssd_times.append(t_center)

    if len(rmssd_vals) < 2:
        return None

    full_t = np.arange(len(processed_df)) / sfreq
    return np.interp(full_t, rmssd_times, rmssd_vals,
                     left=np.nan, right=np.nan)


# ════════════════════════════════════════════════════════════════════════════
# Causal instantaneous rate helper (shared by RESP and ECG)
# ════════════════════════════════════════════════════════════════════════════

def causal_rate(peak_idx: np.ndarray, n_samples: int, sfreq: float) -> np.ndarray:
    """
    Causal instantaneous rate (bpm or rpm) from an array of peak sample indices.

    At each sample t, rate = 60 / duration of the last *completed* inter-peak
    interval.  The interval [peak[i-1], peak[i]] is considered complete once
    peak[i] is reached; that rate is then held constant until peak[i+1].

    Returns NaN for samples before the second peak (no complete interval yet)
    and holds the last known rate after the final peak.
    """
    rate = np.full(n_samples, np.nan)
    for i in range(1, len(peak_idx)):
        interval_s = (peak_idx[i] - peak_idx[i - 1]) / sfreq
        seg_end    = peak_idx[i + 1] if i + 1 < len(peak_idx) else n_samples
        rate[peak_idx[i] : seg_end] = 60.0 / interval_s
    return rate


# ════════════════════════════════════════════════════════════════════════════
# ECG processing  [NEW]
# ════════════════════════════════════════════════════════════════════════════

def preprocess_ecg(ecg_raw: np.ndarray, sfreq: float) -> np.ndarray:
    """
    Custom ECG preprocessing pipeline (applied before NeuroKit2 peak detection):

    1. Notch filter at 0.05 Hz  → removes baseline wander.
    2. Butterworth high-pass at 0.5 Hz  → removes residual linear drifts.
    3. Notch filter at 50 Hz  → removes powerline interference
       (skipped if sfreq ≤ 110 Hz, i.e. 50 Hz ≥ Nyquist).
    4. 3rd-order Savitzky-Golay filter (~50 ms window) → light smoothing.
    """
    sig = ecg_raw.copy().astype(float)

    # 1. Notch at 0.05 Hz (very low-frequency baseline wander)
    b, a = iirnotch(0.05, Q=0.5, fs=sfreq)
    sig = filtfilt(b, a, sig)

    # 2. High-pass Butterworth at 0.5 Hz
    b, a = butter(3, 0.5 / (sfreq / 2.0), btype="high")
    sig = filtfilt(b, a, sig)

    # 3. Notch at 50 Hz (powerline) – only if 50 Hz is below Nyquist
    if sfreq > 110:
        b, a = iirnotch(50.0, Q=30.0, fs=sfreq)
        sig = filtfilt(b, a, sig)

    # 4. Savitzky-Golay smoothing (≈ 50 ms window, 3rd order)
    win = max(5, int(round(sfreq * 0.05)))
    win = win if win % 2 == 1 else win + 1    # window length must be odd
    sig = savgol_filter(sig, window_length=win, polyorder=3)

    return sig


def _spectral_hrv(
    rr_times: np.ndarray,
    rr_intervals: np.ndarray,
    fs_resample: float = 4.0,
) -> dict:
    """
    Compute LF-HRV, HF-HRV and LF/HF ratio from a sequence of RR intervals.

    Method
    ------
    - Linearly interpolate RR intervals onto a regular grid at fs_resample Hz.
    - Estimate PSD via Welch's method.
    - Integrate power within LF (0.04–0.15 Hz) and HF (0.15–0.4 Hz) bands
      using the trapezoidal rule.

    Returns an empty dict when there are too few intervals or the resampled
    signal is too short for Welch.
    """
    if len(rr_intervals) < 4:
        return {}

    t_new = np.arange(rr_times[0], rr_times[-1], 1.0 / fs_resample)
    if len(t_new) < 8:
        return {}

    f_interp    = interp1d(rr_times, rr_intervals, kind="linear",
                           bounds_error=False, fill_value="extrapolate")
    rr_resampled = f_interp(t_new)

    duration  = rr_times[-1] - rr_times[0]
    nperseg   = min(len(rr_resampled),
                    max(8, int(fs_resample * min(duration, 60.0))))
    freqs, psd = welch(rr_resampled, fs=fs_resample, nperseg=nperseg)

    lf_mask = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask = (freqs >= 0.15) & (freqs < 0.40)

    lf = float(_TRAPZ(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else np.nan
    hf = float(_TRAPZ(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else np.nan
    lf_hf = float(lf / hf) if (np.isfinite(lf) and np.isfinite(hf) and hf > 0) else np.nan

    return {"lf": lf, "hf": hf, "lf_hf": lf_hf}


def process_ecg_session(ecg_raw: np.ndarray, sfreq: float) -> dict | None:
    """
    Apply custom preprocessing and NeuroKit2 ECG pipeline to a full session.

    Returns
    -------
    dict with keys:
        ecg_clean : preprocessed signal (same length as input)
        processed : NeuroKit2 DataFrame  (ECG_Rate, ECG_R_Peaks, …)
        info      : NeuroKit2 info dict
    """
    try:
        ecg_clean        = preprocess_ecg(ecg_raw, sfreq)
        processed, info  = nk.ecg_process(ecg_clean, sampling_rate=int(sfreq))
        print("    NeuroKit: Procesamiento ECG exitoso. ✓")
        return {"ecg_clean": ecg_clean, "processed": processed, "info": info}
    except Exception as exc:
        print(f"    [ERROR] ECG processing failed: {exc}")
        return None


def compute_hrv_timeseries(
    processed_df: pd.DataFrame,
    sfreq: float,
    window_sec: float = 30.0,
) -> dict:
    """
    Compute sliding-window HRV metrics (RMSSD, SDNN, LF, HF, LF/HF) centred
    on each RR-interval midpoint, then interpolate to the full sample grid —
    analogous to compute_rrv_timeseries() for respiration.

    Parameters
    ----------
    processed_df : NeuroKit2 ECG DataFrame containing ECG_R_Peaks.
    sfreq        : sampling rate (Hz).
    window_sec   : width of the sliding window in seconds.

    Returns
    -------
    dict with keys 'rmssd', 'sdnn', 'lf', 'hf', 'lf_hf'.
    Values are ndarrays of length len(processed_df) (NaN outside valid range),
    or None when fewer than 4 peaks are detected in the whole session.

    Notes
    -----
    LF power (0.04–0.15 Hz) requires ≥ 25 s of data for proper spectral
    resolution; values computed from shorter windows should be interpreted
    with caution.
    """
    nan_out = {k: None for k in ("rmssd", "sdnn", "lf", "hf", "lf_hf")}

    if "ECG_R_Peaks" not in processed_df.columns:
        return nan_out

    peak_idx = np.where(processed_df["ECG_R_Peaks"].values == 1)[0]
    if len(peak_idx) < 4:
        return nan_out

    peak_times = peak_idx / sfreq
    rr         = np.diff(peak_times)                          # RR intervals (s)
    rr_times   = (peak_times[:-1] + peak_times[1:]) / 2.0   # midpoints

    t_centers = []
    buf = {k: [] for k in ("rmssd", "sdnn", "lf", "hf", "lf_hf")}

    for t_c in rr_times:
        mask   = (rr_times >= t_c - window_sec) & (rr_times <= t_c)
        w_rr   = rr[mask]
        w_times = rr_times[mask]

        if len(w_rr) < 4:
            continue

        t_centers.append(t_c)
        buf["rmssd"].append(
            float(np.sqrt(np.mean(np.diff(w_rr) ** 2))) if len(w_rr) > 1 else np.nan
        )
        buf["sdnn"].append(
            float(np.std(w_rr, ddof=1)) if len(w_rr) > 1 else np.nan
        )

        sp = _spectral_hrv(w_times, w_rr)
        buf["lf"].append(sp.get("lf", np.nan))
        buf["hf"].append(sp.get("hf", np.nan))
        buf["lf_hf"].append(sp.get("lf_hf", np.nan))

    if len(t_centers) < 2:
        return nan_out

    full_t = np.arange(len(processed_df)) / sfreq
    t_arr  = np.array(t_centers)

    return {
        key: np.interp(full_t, t_arr, np.array(vals, dtype=float),
                       left=np.nan, right=np.nan)
        for key, vals in buf.items()
    }


def compute_hrv_epoch(
    processed_df: pd.DataFrame,
    sfreq: float,
    start_idx: int,
    end_idx: int,
) -> dict:
    """
    Compute aggregated HRV metrics from R-peaks inside [start_idx, end_idx].

    Metrics
    -------
    hr_mean   : mean heart rate (bpm) from RR intervals.
    hrv_sdnn  : standard deviation of RR intervals (s).
    hrv_rmssd : root mean square of successive RR differences (s).
    hrv_lf    : LF spectral power (0.04–0.15 Hz), RR resampled at 4 Hz, Welch.
    hrv_hf    : HF spectral power (0.15–0.40 Hz).
    hrv_lf_hf : LF / HF ratio.

    Returns an empty dict if fewer than 3 peaks are found in the epoch.
    """
    mini = processed_df.iloc[start_idx:end_idx].reset_index(drop=True)

    if "ECG_R_Peaks" not in mini.columns:
        return {}

    peak_idx = np.where(mini["ECG_R_Peaks"].values == 1)[0]
    if len(peak_idx) < 3:
        return {}

    peak_times = peak_idx / sfreq
    rr         = np.diff(peak_times)
    rr_times   = (peak_times[:-1] + peak_times[1:]) / 2.0

    out = {}
    out["hr_mean"]   = float(60.0 / np.mean(rr)) if len(rr) > 0 else np.nan
    out["hrv_sdnn"]  = float(np.std(rr, ddof=1))                if len(rr) > 1 else np.nan
    out["hrv_rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) > 1 else np.nan

    sp = _spectral_hrv(rr_times, rr)
    out["hrv_lf"]    = sp.get("lf",    np.nan)
    out["hrv_hf"]    = sp.get("hf",    np.nan)
    out["hrv_lf_hf"] = sp.get("lf_hf", np.nan)

    return out


# ════════════════════════════════════════════════════════════════════════════
# Aggregated stats helper
# ════════════════════════════════════════════════════════════════════════════

def agg_stats(arr: np.ndarray, prefix: str) -> dict:
    """Central tendency + dispersion metrics for an epoch signal."""
    a = np.array(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {f"{prefix}_{s}": np.nan
                for s in ("mean", "std", "min", "max", "median", "q25", "q75", "range")}
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    return {
        f"{prefix}_mean":   float(np.mean(a)),
        f"{prefix}_std":    float(np.std(a, ddof=1) if len(a) > 1 else 0.0),
        f"{prefix}_min":    float(np.min(a)),
        f"{prefix}_max":    float(np.max(a)),
        f"{prefix}_median": float(med),
        f"{prefix}_q25":    float(q25),
        f"{prefix}_q75":    float(q75),
        f"{prefix}_range":  float(np.max(a) - np.min(a)),
    }


# ════════════════════════════════════════════════════════════════════════════
# Main loop
# ════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    base_dir      = args.base_dir
    features_root = args.features_root

    session_log_path = os.path.join(base_dir, "validation_log.json")
    epoch_log_path   = os.path.join(base_dir, "epoch_validation_log.json")

    session_log = load_json(session_log_path)
    epoch_log   = load_json(epoch_log_path)

    if args.subjects is not None:
        subjects = args.subjects
    else:
        subjects = [f"{n:02d}" for n in range(0, 44)]
    sessions = ["a", "b"]
    tasks    = ["sartauditiva", "sartvisual"]

    ts_dfs   = []   # accumulated per (subject, session, task)
    agg_rows = []   # accumulated per (subject, session, task)

    for subject in subjects:
        for session in sessions:
            for task in tasks:
                file_key = f"{session}_{task}"

                # ── 1. Session-level signal quality ──────────────────────────
                sess_entry = (
                    session_log.get("subjects", {})
                               .get(subject, {})
                               .get(file_key, {})
                )
                do_eda  = sess_entry.get("eda",  {}).get("category") == "good"
                do_resp = sess_entry.get("resp", {}).get("category") == "good"
                do_ecg  = sess_entry.get("ecg",  {}).get("category") == "good"  # [NEW]

                if not do_eda and not do_resp and not do_ecg:
                    continue

                # ── 2. File paths ─────────────────────────────────────────────
                eeg_path    = os.path.join(
                    base_dir, f"sub-{subject}", f"ses-{session}", "eeg",
                    f"sub-{subject}_ses-{session}_task-{task}_eeg.fif",
                )
                events_path = os.path.join(
                    base_dir, f"sub-{subject}", f"ses-{session}", "eeg",
                    f"sub-{subject}_ses-{session}_task-{task}_events.tsv",
                )

                if not os.path.exists(eeg_path) or not os.path.exists(events_path):
                    print(f"  [SKIP] {subject}/{file_key} – archivo no encontrado.")
                    continue

                print(f"\n{'='*70}")
                print(f"Sujeto={subject}  Sesión={session}  Tarea={task}")
                print(f"  Señales habilitadas: "
                      f"{'EDA ' if do_eda else ''}{'RESP ' if do_resp else ''}"
                      f"{'ECG' if do_ecg else ''}")

                try:
                    raw       = mne.io.read_raw_fif(eeg_path, preload=True)
                    sfreq     = raw.info["sfreq"]
                    events_df = pd.read_csv(events_path, sep="\t")

                    t_start = 0.0
                    t_end   = float(raw.times[-1])

                    n_session_samples = len(raw.times)

                    # ── 4. Extract raw channel data ───────────────────────────
                    raw_channels = {}
                    for ch in ["GSR", "RESP", "ECG"]:       # [MODIFIED] added ECG
                        if ch in raw.ch_names:
                            raw_channels[ch] = raw.get_data(picks=[ch])[0]

                    # ── 5. Session-level EDA decomposition ────────────────────
                    eda_sess = None
                    smna_sess = None
                    smna_auc_ts = None
                    if do_eda and "GSR" in raw_channels:
                        print("  → Procesando EDA (NeuroKit)…")
                        eda_sess = extract_eda_components(raw_channels["GSR"], sfreq)
                        if eda_sess is None:
                            print("  [WARN] EDA descartada por error en descomposición.")
                        else:
                            print("  → Extrayendo SMNA (cvxEDA)…")
                            smna_sess = extract_smna_cvxeda(
                                eda_sess["eda_clean"], sfreq,
                                target_sfreq=args.smna_cvxeda_sfreq,
                            )
                            if smna_sess is not None:
                                smna_auc_ts = rolling_auc_causal(
                                    smna_sess, sfreq,
                                    window_sec=args.smna_auc_window_sec,
                                )

                    # ── 6. Session-level RESP processing ──────────────────────
                    resp_sess = None
                    if do_resp and "RESP" in raw_channels:
                        print("  → Procesando RESP…")
                        resp_sess = process_resp_session(raw_channels["RESP"], sfreq)
                        if resp_sess is None:
                            print("  [WARN] RESP descartada por error en procesamiento.")

                    resp_rrv_ts    = None
                    rsp_causal_rate = None
                    if resp_sess is not None:
                        resp_rrv_ts = compute_rrv_timeseries(
                            resp_sess["processed"], sfreq, window_sec=args.rrv_window_sec
                        )
                        if resp_rrv_ts is None:
                            print("    [WARN] RRV continuo no calculado (insuficientes peaks).")
                        rsp_pk = np.where(
                            resp_sess["processed"]["RSP_Peaks"].values == 1
                        )[0]
                        rsp_causal_rate = causal_rate(rsp_pk, n_session_samples, sfreq)

                    # ── 7. Session-level ECG processing  [NEW] ────────────────
                    ecg_sess        = None
                    ecg_hrv_ts      = None
                    ecg_causal_rate = None
                    if do_ecg and "ECG" in raw_channels:
                        print("  → Procesando ECG…")
                        ecg_sess = process_ecg_session(raw_channels["ECG"], sfreq)
                        if ecg_sess is None:
                            print("  [WARN] ECG descartada por error en procesamiento.")
                        else:
                            ecg_hrv_ts = compute_hrv_timeseries(
                                ecg_sess["processed"], sfreq,
                                window_sec=args.hrv_window_sec,
                            )
                            if all(v is None for v in ecg_hrv_ts.values()):
                                print("    [WARN] HRV continuo no calculado "
                                      "(insuficientes R-peaks).")
                            ecg_pk = np.where(
                                ecg_sess["processed"]["ECG_R_Peaks"].values == 1
                            )[0]
                            ecg_causal_rate = causal_rate(
                                ecg_pk, n_session_samples, sfreq
                            )

                    # ── 7.5 Pseudo-BIDS output directory ────────────────────
                    bids_dir = os.path.join(
                        features_root, f"sub-{subject}", f"ses-{session}", "peripheral",
                    )
                    os.makedirs(bids_dir, exist_ok=True)
                    base_name = f"sub-{subject}_ses-{session}_task-{task}"

                    session_data = {
                        "time_s": np.arange(n_session_samples, dtype=np.float64) / sfreq,
                    }
                    if eda_sess is not None:
                        session_data["eda_clean"] = np.asarray(eda_sess["eda_clean"], dtype=np.float64)
                        session_data["scl"]       = np.asarray(eda_sess["scl"],       dtype=np.float64)
                        session_data["scr"]       = np.asarray(eda_sess["scr"],       dtype=np.float64)
                        if smna_sess is not None:
                            session_data["smna"]     = np.asarray(smna_sess,    dtype=np.float64)
                        if smna_auc_ts is not None:
                            session_data["smna_auc"] = np.asarray(smna_auc_ts, dtype=np.float64)
                    if resp_sess is not None:
                        session_data["resp_clean"] = np.asarray(resp_sess["resp_clean"], dtype=np.float64)
                        if rsp_causal_rate is not None:
                            session_data["rsp_rate"] = np.asarray(rsp_causal_rate, dtype=np.float64)
                        if resp_rrv_ts is not None:
                            session_data["rrv_rmssd"] = np.asarray(resp_rrv_ts, dtype=np.float64)
                    if ecg_sess is not None:
                        session_data["ecg_clean"] = np.asarray(ecg_sess["ecg_clean"], dtype=np.float64)
                        if ecg_causal_rate is not None:
                            session_data["ecg_rate"] = np.asarray(ecg_causal_rate, dtype=np.float64)
                        if ecg_hrv_ts is not None:
                            for _k in ("rmssd", "sdnn", "lf", "hf", "lf_hf"):
                                _v = ecg_hrv_ts.get(_k)
                                if _v is not None:
                                    session_data[f"hrv_{_k}_ts"] = np.asarray(_v, dtype=np.float64)

                    # Length sanity (truncate / pad-with-NaN if anything mismatches sfreq*n_samples)
                    for _k in list(session_data.keys()):
                        _arr = session_data[_k]
                        if len(_arr) != n_session_samples:
                            if len(_arr) > n_session_samples:
                                session_data[_k] = _arr[:n_session_samples]
                            else:
                                _padded = np.full(n_session_samples, np.nan, dtype=np.float64)
                                _padded[:len(_arr)] = _arr
                                session_data[_k] = _padded

                    session_ts_path = os.path.join(
                        bids_dir,
                        f"{base_name}_desc-session_timeseries.tsv",
                    )
                    pd.DataFrame(session_data).to_csv(
                        session_ts_path, sep="\t", index=False, float_format="%.6g"
                    )
                    print(f"  💾 Sesión TS → {session_ts_path}  "
                          f"({n_session_samples:,} muestras × {len(session_data)} cols)")

                    # ── 8. Epoch loop ─────────────────────────────────────────
                    epoch_entries = (
                        epoch_log.get("subjects", {})
                                 .get(subject, {})
                                 .get(file_key, {})
                    )
                    if not epoch_entries:
                        print("  [SKIP] Sin épocas en epoch_log.")
                        continue

                    n_epoch_samples = int(args.window_sec * sfreq)

                    for probe_id, probe_data in epoch_entries.items():

                        # Signal availability: cross-check session AND epoch quality
                        eda_ok  = (
                            eda_sess is not None and
                            probe_data.get("eda",  {}).get("category") == "good"
                        )
                        resp_ok = (
                            resp_sess is not None and
                            probe_data.get("resp", {}).get("category") == "good"
                        )
                        ecg_ok  = (                                              # [NEW]
                            ecg_sess is not None and
                            probe_data.get("ecg",  {}).get("category") == "good"
                        )

                        if not eda_ok and not resp_ok and not ecg_ok:
                            continue

                        # ── Metadata ──────────────────────────────────────────
                        meta_src = (probe_data.get("eda")
                                    or probe_data.get("resp")
                                    or probe_data.get("ecg")   # [MODIFIED] fallback
                                    or {})
                        onset_s    = meta_src.get("onset_s")
                        attention  = meta_src.get("attention",  "?")
                        content    = meta_src.get("content",    "?")
                        confidence = meta_src.get("confidence", "?")
                        immersion  = meta_src.get("immersion",  "?")

                        if onset_s is None:
                            print(f"    [SKIP] {probe_id}: onset_s no encontrado.")
                            continue

                        # ── Convert onset to cropped-signal indices ────────────
                        onset_in_crop = float(onset_s) - t_start
                        end_idx   = int(round(onset_in_crop * sfreq))
                        start_idx = end_idx - n_epoch_samples

                        if start_idx < 0:
                            print(f"    [SKIP] {probe_id}: época empieza antes del inicio.")
                            continue
                        if end_idx > n_session_samples:
                            print(f"    [SKIP] {probe_id}: onset fuera del rango.")
                            continue

                        actual_n = end_idx - start_idx
                        t_rel    = np.linspace(-args.window_sec, 0.0, actual_n)

                        epoch_meta = dict(
                            subject    = subject,
                            session    = session,
                            task       = task,
                            probe_id   = probe_id,
                            attention  = attention,
                            content    = content,
                            confidence = confidence,
                            immersion  = immersion,
                        )

                        # ── Build time-series epoch DataFrame ─────────────────
                        ts_dict = {**epoch_meta, "time_rel": t_rel}

                        if eda_ok:
                            e = eda_sess
                            ep_eda_clean = e["eda_clean"][start_idx:end_idx]
                            ep_scl       = e["scl"][start_idx:end_idx]
                            ep_scr       = e["scr"][start_idx:end_idx]
                            ep_smna      = (smna_sess[start_idx:end_idx]
                                            if smna_sess is not None else None)
                            ep_smna_auc  = (smna_auc_ts[start_idx:end_idx]
                                            if smna_auc_ts is not None else None)
                            ts_dict.update({
                                "eda_clean": ep_eda_clean,
                                "scl":       ep_scl,
                                "scr":       ep_scr,
                            })
                            if ep_smna is not None:
                                ts_dict["smna"]     = ep_smna
                            if ep_smna_auc is not None:
                                ts_dict["smna_auc"] = ep_smna_auc

                        if resp_ok:                                              # [MODIFIED]
                            r = resp_sess
                            ep_resp_clean = r["resp_clean"][start_idx:end_idx]
                            ep_rsp_rate   = rsp_causal_rate[start_idx:end_idx]
                            ts_dict.update({
                                "resp_clean": ep_resp_clean,
                                "rsp_rate":   ep_rsp_rate,
                                "rrv_rmssd":  (resp_rrv_ts[start_idx:end_idx]
                                               if resp_rrv_ts is not None else None),
                            })

                        if ecg_ok:                                               # [NEW]
                            e = ecg_sess
                            ep_ecg_clean = e["ecg_clean"][start_idx:end_idx]
                            ep_ecg_rate  = ecg_causal_rate[start_idx:end_idx]
                            ts_dict.update({
                                "ecg_clean":    ep_ecg_clean,
                                "ecg_rate":     ep_ecg_rate,
                                "hrv_rmssd_ts": (ecg_hrv_ts["rmssd"][start_idx:end_idx]
                                                 if ecg_hrv_ts.get("rmssd") is not None
                                                 else None),
                                "hrv_sdnn_ts":  (ecg_hrv_ts["sdnn"][start_idx:end_idx]
                                                 if ecg_hrv_ts.get("sdnn") is not None
                                                 else None),
                                "hrv_lf_ts":    (ecg_hrv_ts["lf"][start_idx:end_idx]
                                                 if ecg_hrv_ts.get("lf") is not None
                                                 else None),
                                "hrv_hf_ts":    (ecg_hrv_ts["hf"][start_idx:end_idx]
                                                 if ecg_hrv_ts.get("hf") is not None
                                                 else None),
                                "hrv_lf_hf_ts": (ecg_hrv_ts["lf_hf"][start_idx:end_idx]
                                                 if ecg_hrv_ts.get("lf_hf") is not None
                                                 else None),
                            })

                        ts_dfs.append(pd.DataFrame(ts_dict))

                        # ── Build aggregated metrics row ──────────────────────
                        agg_row = {**epoch_meta}

                        if eda_ok:
                            agg_row.update(agg_stats(ep_scl, "scl"))
                            agg_row.update(agg_stats(ep_scr, "scr"))
                            if ep_smna is not None and len(ep_smna) > 1:
                                smna_arr = np.asarray(ep_smna, dtype=float)
                                if np.all(np.isfinite(smna_arr)):
                                    agg_row["smna_auc"] = float(
                                        _TRAPZ(smna_arr, dx=1.0 / sfreq)
                                    )
                                else:
                                    agg_row["smna_auc"] = np.nan
                            else:
                                agg_row["smna_auc"] = np.nan

                        if resp_ok:
                            agg_row.update(agg_stats(ep_rsp_rate, "rsp_rate"))
                            rrv_metrics = compute_rrv_epoch(
                                resp_sess["processed"], sfreq, start_idx, end_idx
                            )
                            agg_row.update(rrv_metrics)

                        if ecg_ok:                                               # [NEW]
                            agg_row.update(agg_stats(ep_ecg_rate, "ecg_rate"))
                            hrv_metrics = compute_hrv_epoch(
                                ecg_sess["processed"], sfreq, start_idx, end_idx
                            )
                            agg_row.update(hrv_metrics)

                        agg_rows.append(agg_row)

                except Exception as exc:
                    print(f"  [ERROR] {subject}/{file_key}: {exc}")
                    traceback.print_exc()
                    continue

                # ── Flush per (subject, session, task) — pseudo-BIDS ─────
                if ts_dfs:
                    df_ts = pd.concat(ts_dfs, ignore_index=True)
                    id_cols = ["subject", "session", "task", "probe_id",
                               "attention", "content", "confidence", "immersion", "time_rel"]
                    feat_cols = [c for c in df_ts.columns if c not in id_cols]
                    df_ts = df_ts[id_cols + feat_cols]
                    ts_path = os.path.join(bids_dir, f"{base_name}_desc-timeseries_features.tsv")
                    df_ts.to_csv(ts_path, sep="\t", index=False)
                    print(f"  💾 TS → {ts_path}  ({len(df_ts):,} filas)")
                    ts_dfs = []

                if agg_rows:
                    df_agg = pd.DataFrame(agg_rows)
                    id_cols_agg = ["subject", "session", "task", "probe_id",
                                   "attention", "content", "confidence", "immersion"]
                    feat_cols_agg = [c for c in df_agg.columns if c not in id_cols_agg]
                    df_agg = df_agg[id_cols_agg + feat_cols_agg]
                    agg_path = os.path.join(bids_dir, f"{base_name}_desc-aggregated_features.tsv")
                    df_agg.to_csv(agg_path, sep="\t", index=False)
                    print(f"  💾 AGG → {agg_path}  ({len(df_agg):,} filas)")
                    agg_rows = []

    print("=" * 70)
    print(f"✅ Extracción completada.")
    print(f"   Outputs pseudo-BIDS en {features_root}/sub-*/ses-*/peripheral/")


if __name__ == "__main__":
    main()