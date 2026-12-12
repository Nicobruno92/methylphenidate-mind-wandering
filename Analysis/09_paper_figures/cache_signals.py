"""Cache EEG signals for the paper figures (run on the cluster via sbatch).

Reuses the exact loaders of ``04_eeg/markers_analysis/make_signal_combined_plot.py``:
grand-average ROI ERPs per treatment and per mental state, and per-channel LMM
t-maps (treatment and each state vs on-task) for the spectral bands. Writes one
``.npz`` per ERP marker and per band into ``signals.cache_dir``.

Usage
-----
    python 09_paper_figures/cache_signals.py      # from Analysis/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS_ROOT / "04_eeg" / "markers_analysis"))
import make_signal_combined_plot as msp  # noqa: E402


def main() -> None:
    """Compute and save ERP grand averages and topographic t-maps."""
    cfg = yaml.safe_load(open(ANALYSIS_ROOT / "09_paper_figures" / "config.yaml"))["signals"]
    out = ANALYSIS_ROOT / cfg["cache_dir"]; out.mkdir(parents=True, exist_ok=True)
    ecfg = msp.load_config(ANALYSIS_ROOT / cfg["eeg_config"])
    repo = msp._REPO_ROOT
    rois_def = msp.load_rois_def(repo / "Analysis" / "04_eeg" / "junifer_markers" / "2.aggregate_probes" / "config.yaml")
    subjects = [d.name.replace("sub-", "") for d in sorted((repo / "data" / "features").glob("sub-*")) if d.is_dir()]
    sessions, tasks = ecfg["sessions"], ecfg["tasks"]
    states, ref = ecfg["key_mental_states"], ecfg["reference_mental_state"]
    tmap = msp.load_treatment_assignment(repo)
    windows = msp.load_erp_windows(repo)

    for marker in cfg["erp_markers"]:
        mc = ecfg["markers"][marker]
        roi_ch = msp.resolve_roi_channels(mc["rois"], rois_def)
        task_filter = mc.get("task_filter", [None])[0] if mc.get("task_filter") else None
        trt, st = msp.load_grand_avg_erps(repo, subjects, sessions, tasks, roi_ch, tmap, states, ref, task_filter)
        arrs = {"window": np.array(windows[marker]), "roi_channels": np.array(roi_ch)}
        for k, v in {**trt, **st}.items():
            arrs["times"] = np.asarray(v["times"])
            arrs[f"{k}__mean"], arrs[f"{k}__sem"], arrs[f"{k}__n"] = np.asarray(v["mean"]), np.asarray(v["sem"]), np.asarray(v["n"])
        np.savez(out / f"erp_{marker}.npz", **arrs)
        print(f"saved erp_{marker}.npz", flush=True)

    probe_df = msp.load_junifer_probe_df(repo, cfg["topo_epoch_type"], None)
    channels = sorted(probe_df["channel"].dropna().unique().tolist())
    for band, col in cfg["topo_bands"].items():
        trt_t, st_t = msp.compute_topo_tvalues(probe_df, col, channels, tmap, states, ref, winning_model=cfg["topo_model"])
        arrs = {"channels": np.array(channels), "mph__t": trt_t["diff"]}
        for s in states:
            if s != ref:
                arrs[f"{s}__t"] = st_t[f"{s}_diff"]
        np.savez(out / f"topo_{band}.npz", **arrs)
        print(f"saved topo_{band}.npz", flush=True)


if __name__ == "__main__":
    main()
