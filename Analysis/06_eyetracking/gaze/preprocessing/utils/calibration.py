"""
Calibration data parser for the Gazepoint GP3 eye-tracker.

The Gazepoint experiment software writes a plain-text calibration results file
after each 5-point validation procedure.  This module parses that file into a
structured DataFrame and computes per-point accuracy metrics.

Calibration file format (example)
----------------------------------
    CALX1: 0.5       ← target X (normalized 0–1)
    CALY1: 0.5       ← target Y (normalized 0–1)
    LX1:   0.56984   ← left-eye measured X
    LY1:   0.39956   ← left-eye measured Y
    LV1:   1         ← left-eye validity (1 = valid, 0 = invalid)
    RX1:   0.55802   ← right-eye measured X
    RY1:   0.40381   ← right-eye measured Y
    RV1:   1         ← right-eye validity
    ...  (repeated for each calibration point)
    SUMMARY:
      AVE_ERROR: 90.11   ← mean error across valid points (pixels)
      VALID_POINTS: 5

Public API
----------
parse_calibration_txt  – parse one .txt file → (DataFrame, summary dict)
find_calibration_txt   – locate calibration file for subject / session / task
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_calibration_txt(
    txt_path: str | Path,
    screen_width: int = 1920,
    screen_height: int = 1080,
) -> tuple[pd.DataFrame, dict]:
    """
    Parse a Gazepoint calibration results .txt file.

    Parameters
    ----------
    txt_path : path-like
        Path to the calibration .txt file.
    screen_width, screen_height : int
        Pixel dimensions of the display, used to compute pixel-space errors.

    Returns
    -------
    calib_df : pd.DataFrame
        One row per calibration point with columns:
            point (1-indexed int),
            target_x_norm, target_y_norm  (normalized target position),
            left_x_norm,   left_y_norm    (normalized measured position, left eye),
            left_valid                     (bool),
            right_x_norm,  right_y_norm   (normalized, right eye),
            right_valid                    (bool),
            error_x_px, error_y_px        (signed error in pixels, mean of valid eyes),
            error_euclidean_px             (Euclidean error, pixels)

    summary : dict
        Raw SUMMARY block values plus derived metrics:
            ave_error_px, valid_points, screen_width, screen_height,
            mean_error_euclidean_px, max_error_euclidean_px
    """
    txt_path = Path(txt_path)
    text = txt_path.read_text(encoding="utf-8", errors="replace")

    # Parse all key-value lines  (KEY: value)
    kv: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Z0-9_]+)\s*:\s*([\d.eE+-]+)", line)
        if m:
            kv[m.group(1)] = float(m.group(2))

    # Detect how many calibration points are present
    point_indices = sorted(set(
        int(re.sub(r"[^0-9]", "", k))
        for k in kv
        if re.match(r"^CALX\d+$", k)
    ))

    rows = []
    for i in point_indices:
        tx = kv.get(f"CALX{i}", np.nan)
        ty = kv.get(f"CALY{i}", np.nan)
        lx = kv.get(f"LX{i}",   np.nan)
        ly = kv.get(f"LY{i}",   np.nan)
        lv = bool(kv.get(f"LV{i}", 0))
        rx = kv.get(f"RX{i}",   np.nan)
        ry = kv.get(f"RY{i}",   np.nan)
        rv = bool(kv.get(f"RV{i}", 0))

        # Mean measured position across valid eyes
        valid_xs = [x for x, v in [(lx, lv), (rx, rv)] if v and not np.isnan(x)]
        valid_ys = [y for y, v in [(ly, lv), (ry, rv)] if v and not np.isnan(y)]

        if valid_xs:
            mean_x = np.mean(valid_xs)
            mean_y = np.mean(valid_ys)
            err_x_px = (mean_x - tx) * screen_width
            err_y_px = (mean_y - ty) * screen_height
            err_euc_px = np.sqrt(err_x_px**2 + err_y_px**2)
        else:
            err_x_px = err_y_px = err_euc_px = np.nan

        rows.append({
            "point":          i,
            "target_x_norm":  tx,
            "target_y_norm":  ty,
            "left_x_norm":    lx,
            "left_y_norm":    ly,
            "left_valid":     lv,
            "right_x_norm":   rx,
            "right_y_norm":   ry,
            "right_valid":    rv,
            "error_x_px":     round(err_x_px,  3) if not np.isnan(err_x_px)  else np.nan,
            "error_y_px":     round(err_y_px,  3) if not np.isnan(err_y_px)  else np.nan,
            "error_euclidean_px": round(err_euc_px, 3) if not np.isnan(err_euc_px) else np.nan,
        })

    calib_df = pd.DataFrame(rows)

    # Summary
    summary = {
        "ave_error_px":   kv.get("AVE_ERROR",    np.nan),
        "valid_points":   int(kv.get("VALID_POINTS", len(rows))),
        "n_points":       len(rows),
        "screen_width":   screen_width,
        "screen_height":  screen_height,
    }
    if not calib_df.empty and calib_df["error_euclidean_px"].notna().any():
        summary["mean_error_euclidean_px"] = round(
            float(calib_df["error_euclidean_px"].mean()), 3
        )
        summary["max_error_euclidean_px"]  = round(
            float(calib_df["error_euclidean_px"].max()), 3
        )

    return calib_df, summary


# ---------------------------------------------------------------------------
# File finder
# ---------------------------------------------------------------------------

def find_calibration_txt(
    results_root: str | Path,
    subject: str,
    session: str,
    task: str,
) -> Path | None:
    """
    Locate the calibration .txt file for a given subject / session / task.

    Expected path (produced by the experiment software):
        results/sub-{subject}/ses-{session}/physio/
            sub-{subject}_ses-{session}_task-{task}_calibration_results.txt

    Returns None if the file does not exist.
    """
    p = (
        Path(results_root)
        / f"sub-{subject}"
        / f"ses-{session}"
        / "physio"
        / f"sub-{subject}_ses-{session}_task-{task}_calibration_results.txt"
    )
    return p if p.exists() else None
