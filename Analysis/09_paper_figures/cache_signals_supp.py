"""Cache per-participant condition traces for the supplementary signal figures.

Run on the cluster (``cache_signals_supp.sbatch``). For each signal, every
participant's mean trace is computed per condition (Placebo / Methylphenidate
pooled over the six analysed states; on-task / spontaneous pooled over
treatment), first per recording then averaged across recordings. Saving
participant-level traces lets the figure draw difference waves with a
between-participant 95 % CI. Loaders are imported from the pipelines'
own signal-plot scripts so the epochs are the same ones they plot.

Signals
-------
pupil_evoked : correct-Go-trial-locked pupil, baseline-corrected, divided by
               the recording's SD (z, a.u.) — as 02_pupil_signal_plots.
pupil_tonic  : 12-s pre-probe pupil epochs (QA npz of pupil_markers). Each epoch is
               baseline-corrected to its last 500 ms, so the tonic level is removed:
               a drift toward the probe, not BPD. Not used for the BPD panels.
pupil_bpd    : the tonic baseline pupil BPD is read from (pypillometry baseline,
               re-estimated as pupil_markers.py does), 12 s before each probe, not
               baseline-corrected, z-scored with the probe-level BPD mean / SD.
ecg_rate / rsp_rate : 12-s pre-probe heart / respiration rate (bpm, rpm),
               QA-masked as 02_peripheral_signal_plots.
rt           : RT of the Go trials preceding each probe (ms), by trial position.
erp_<marker> : ROI ERP (µV) of the Go trials preceding each probe, with the
               selection of 04_eeg/markers_analysis/make_signal_combined_plot.py
               (distance 0-5, treatment = all those trials, state = by content).
               Recordings at another sampling rate are resampled to
               ``erp_sfreq`` instead of being skipped (the pipeline loader takes
               the first file read as the reference and drops the rest, which
               left the P1-visual grand average empty).

Usage
-----
    python 09_paper_figures/cache_signals_supp.py            # all stages, from Analysis/
    python 09_paper_figures/cache_signals_supp.py erp        # one stage (rt, peripheral, pupil, pupil_bpd, erp);
    python 09_paper_figures/cache_signals_supp.py pupil_bpd_one 7   # one recording of the BPD array (cache_bpd_array.sbatch)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ANALYSIS_ROOT.parent


def load_module(path: Path, name: str):
    """Import a pipeline script whose file name is not a valid identifier."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.path.insert(0, str(path.parent)); spec.loader.exec_module(mod)
    return mod


def participant_means(rows: list[tuple[str, str, np.ndarray]], conds: list[str]) -> dict:
    """rows = (participant, condition, recording-mean trace) -> {cond__data, cond__subj}.

    Recordings of the same participant and condition are averaged. Rows of condition
    ``__level`` (recording means, see recording_rows) are added back to the state traces, so
    recording-centred state traces return to the participant's own level and units.
    """
    level = {}
    for s, cc, tr in rows:
        if cc == "__level":
            level.setdefault(s, []).append(tr)
    out = {}
    for c in conds:
        per = {}
        for s, cc, tr in rows:
            if cc == c:
                per.setdefault(s, []).append(tr)
        subs = sorted(per)
        out[f"{c}__subj"] = np.array(subs)
        out[f"{c}__data"] = np.array([np.nanmean(per[s], axis=0) + (np.nanmean(level[s], axis=0) if s in level and c not in
                                      ("Placebo", "Methylphenidate") else 0) for s in subs])
    return out


def recording_rows(epochs: np.ndarray, sub: str, treatment: str, states: np.ndarray, groups: dict, keep: list,
                   centre: bool) -> list:
    """Mean trace of one recording for each cached condition.

    centre: state traces are taken relative to this recording's mean over all analysed probes
    (its level is returned as a ``__level`` row and added back per participant), so a state's
    trace compares probes within the same session, as the LMM does with treatment in the model.
    Without it, a state reported mostly under one treatment inherits that session's level.
    """
    rows = []
    valid = np.isin(states, keep)
    if not valid.any():
        return rows
    rec = np.nanmean(epochs[valid], axis=0)
    rows.append((sub, treatment, rec))
    if centre:
        rows.append((sub, "__level", rec))
    for st in groups["state"]:
        m = states == st
        if m.any():
            rows.append((sub, st, np.nanmean(epochs[m], axis=0) - (rec if centre else 0)))
    return rows


def resample(t: np.ndarray, mat: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """Linear interpolation of every row onto t_new (NaN-aware: NaN rows stay NaN)."""
    return np.array([np.interp(t_new, t, r) if np.isfinite(r).mean() > 0.5 else np.full(len(t_new), np.nan) for r in mat])


def cache_pupil(cfg: dict, keep: list, out: Path) -> None:
    """Evoked (trial-locked) and tonic (pre-probe) pupil traces per participant."""
    pp = load_module(ANALYSIS_ROOT / "06_eyetracking/pupil/stats/02_pupil_signal_plots.py", "pupil_sig")
    pp._VARIANT_NAME = cfg["pupil_variant"]
    qa = pd.read_csv(REPO_ROOT / cfg["pupil_qa_file"], dtype={"subject": str})
    qa = qa[qa["variant"] == cfg["pupil_variant"]]
    failed = {(r.subject, r.session, r.task) for r in qa.itertuples() if not r.passed}
    groups = cfg["groups"]; conds = groups["treatment"] + groups["state"]

    rows, t_ev = [], np.linspace(*cfg["evoked_window_ms"], cfg["evoked_n_points"])  # recordings differ in sampling rate
    for sub, ses, task, npz, tsv in pp.find_epoch_files("evoked"):
        if (sub, ses, task) in failed:
            continue
        d = pp.load_evoked_epochs_with_state(sub, ses, npz, tsv)
        if d is None or len(d["epochs"]) == 0:
            continue
        ep = pp._apply_baseline(d["epochs"], d["t_rel"], cfg["evoked_baseline_ms"])
        ep = resample(d["t_rel"], ep / np.nanstd(ep), t_ev)
        rows += recording_rows(ep, sub, d["treatment"], d["mental_state"], groups, keep, cfg["state_centring"] == "recording")
    np.savez(out / "supp_pupil_evoked.npz", t=t_ev, **participant_means(rows, conds))
    print(f"pupil_evoked: {len(rows)} recording-condition traces")

    data = []
    for sub, ses, task, npz, tsv in pp.find_epoch_files("probe"):
        if (sub, ses, task) in failed:
            continue
        d = pp.load_probe_epochs_with_state(sub, ses, npz, tsv)
        if d is not None and len(d["epochs"]):
            data.append(d)
    data = pp._global_normalize_probe_data(data)
    t_new = np.linspace(*cfg["tonic_window_ms"], cfg["n_points"])
    rows = []
    for d in data:
        rows += recording_rows(resample(d["t_rel"], d["epochs"], t_new), d["subject"], d["treatment"], d["mental_state"], groups, keep, cfg["state_centring"] == "recording")
    np.savez(out / "supp_pupil_tonic.npz", t=t_new, **participant_means(rows, conds))
    print(f"pupil_tonic: {len(rows)} recording-condition traces")


def _probe_index(trial_type: str) -> float:
    """probe-N token of a trial_type (as 00_prepare_pupil_dataset.parse_probe_index_from_type); NaN if not numeric."""
    tok = [p for p in str(trial_type).split("/") if p.startswith("probe-")]
    return float(tok[0].split("-", 1)[1]) if tok and tok[0].split("-", 1)[1].isdigit() else np.nan


def _tonic_baseline_epochs(args: tuple) -> tuple:
    """One recording: pypillometry tonic baseline (as pupil_markers.py BPD) epoched before each probe."""
    import json
    import logging
    import pypillometry as pp
    pkl, sub, ses, task, method, fs, t_new, probe_label = args
    logging.getLogger("pypillometry").setLevel(logging.ERROR)
    base = str(pkl).replace("_pupil.pkl", "")
    eye = json.load(open(base + "_pupil.json"))["SelectedEye"]
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ev = ev[ev["trial_type"].astype(str).str.contains(probe_label)]
    ev = ev.assign(probe_index=ev["trial_type"].apply(_probe_index)).dropna(subset=["probe_index"])
    d = pp.PupilData.from_file(str(pkl)).downsample(fs).pupil_estimate_baseline(method=method)
    tx = np.asarray(d.tx, dtype=float) / 1000; bl = np.asarray(d.data[eye, "baseline"], dtype=float)
    mat = np.array([np.interp(o + t_new, tx, bl, left=np.nan, right=np.nan) for o in ev["onset"].to_numpy()])
    return int(sub), ses, task, ev["probe_index"].astype(int).to_numpy(), mat


def _bpd_jobs(cfg: dict, keep: list) -> tuple[list, pd.DataFrame, np.ndarray]:
    """Recordings of the LMM input (one array task each), the probe table and the time grid."""
    mcfg = yaml.safe_load(open(ANALYSIS_ROOT / "06_eyetracking/pupil/markers/config.yaml"))
    bcfg = mcfg["probes"]["bpd_calculation"]; probe_label = mcfg.get("events", {}).get("probe_label", "THOUGHT_PROBE")
    uni = pd.read_csv(REPO_ROOT / cfg["pupil_unified_file"])
    t_new = np.linspace(*np.array(cfg["tonic_window_ms"]) / 1000, cfg["n_points"])
    jobs = []
    for (sid, ses, task), _ in uni[uni["probe_response"].isin(keep)].groupby(["ID", "session", "task"]):
        pkl = REPO_ROOT / "data/derivatives" / f"sub-{sid:02d}" / f"ses-{ses}" / "pupil" / \
            f"sub-{sid:02d}_ses-{ses}_task-{task}_desc-{cfg['pupil_variant']}_pupil.pkl"
        jobs.append((pkl, sid, ses, task, bcfg["method"], bcfg["downsample_hz"], t_new, probe_label))
    return jobs, uni, t_new


def cache_pupil_bpd_one(cfg: dict, keep: list, out: Path, task_id: int) -> None:
    """Array task: tonic baseline epochs of one recording -> bpd_parts/<recording>.npz."""
    jobs, _, _ = _bpd_jobs(cfg, keep)
    sid, ses, task, pidx, mat = _tonic_baseline_epochs(jobs[task_id])
    (out / "bpd_parts").mkdir(exist_ok=True)
    np.savez(out / "bpd_parts" / f"sub-{sid:02d}_ses-{ses}_task-{task}.npz", probe_index=pidx, epochs=mat)
    print(f"bpd part {task_id}/{len(jobs)}: sub-{sid:02d} ses-{ses} {task}, {len(pidx)} probes", flush=True)


def cache_pupil_bpd(cfg: dict, keep: list, out: Path) -> None:
    """Tonic baseline pupil (the signal BPD is read from) over the pre-probe window.

    pupil_markers.py estimates a continuous tonic baseline per recording (pypillometry
    pupil_estimate_baseline, bpd_calculation method, downsampled) and reads BPD from it at each
    trial onset (bpd_trial_mean) and at the probe (bpd_baseline_px). Its output is not saved, so
    it is re-estimated from the Stage-1 pickles with the same method, eye and rate (array stage
    pupil_bpd_one, one recording per task) and epoched over tonic_window_ms without baseline
    correction. This stage combines the parts: probes, state and treatment of the LMM input,
    z-scored with the mean / SD of the probe-level bpd_trial_mean.
    """
    jobs, uni, t_new = _bpd_jobs(cfg, keep)
    mu, sd = uni["bpd_trial_mean"].mean(), uni["bpd_trial_mean"].std()
    uni = uni[uni["probe_response"].isin(keep)]
    rows, n_probes = [], 0
    for _, sid, ses, task, *_ in jobs:
        z = np.load(out / "bpd_parts" / f"sub-{sid:02d}_ses-{ses}_task-{task}.npz")
        pidx, mat = z["probe_index"], z["epochs"]
        g = uni[(uni["ID"] == sid) & (uni["session"] == ses) & (uni["task"] == task)].set_index("probe_index")
        m = np.isin(pidx, g.index)
        states = g.loc[pidx[m], "probe_response"].to_numpy(); n_probes += m.sum()
        rows += recording_rows((mat[m] - mu) / sd, f"{sid:02d}", g["treatment"].iloc[0], states, cfg["groups"], keep,
                               cfg["state_centring"] == "recording")
    conds = cfg["groups"]["treatment"] + cfg["groups"]["state"]
    np.savez(out / "supp_pupil_bpd.npz", t=t_new, **participant_means(rows, conds))
    print(f"pupil_bpd: {len(rows)} recording-condition traces, {n_probes} probes of {len(uni)} in the LMM input")


def cache_peripheral(cfg: dict, keep: list, out: Path) -> None:
    """Pre-probe heart-rate and respiration-rate traces per participant (QA-masked)."""
    ps = load_module(ANALYSIS_ROOT / "07_peripheral/stats/02_peripheral_signal_plots.py", "periph_sig")
    chans = cfg["periph_channels"]; groups = cfg["groups"]; conds = groups["treatment"] + groups["state"]
    df = pd.read_csv(ps.TS_CSV, usecols=["subject", "session", "task", "probe_id", "content", "time_rel"] + chans)
    df["ID"] = df["subject"].astype(int); df["session"] = df["session"].astype(str).str.lower()
    df = df.rename(columns={"content": "probe_response"})
    df = df[df["probe_response"].isin(keep)].merge(ps.load_treatment(ps.TREATMENT_FILE), on=["ID", "session"], how="inner")
    qa = ps.load_qa_table(ps.VALIDATION_LOG); bad = qa[qa["category"] == "bad"]
    modality = {ch: mod for ch, _, mod in ps.ALL_CHANNELS}
    for ch in chans:
        keys = {(int(r.ID), r.session, r.task) for r in bad[bad["modality"] == modality[ch]].itertuples()}
        mask = pd.MultiIndex.from_arrays([df["ID"], df["session"], df["task"]]).isin(list(keys))
        df.loc[mask, ch] = np.nan
    n_per = df.groupby(["ID", "session", "task", "probe_id"]).size().iloc[0]
    meta, arrays = ps.build_epoch_arrays(df, chans, n_per)
    t_full = np.linspace(ps.TMIN_S, ps.TMAX_S, n_per)
    t_new = np.linspace(ps.TMIN_S, ps.TMAX_S, cfg["n_points"])
    for ch in chans:
        mat = resample(t_full, arrays[ch], t_new); rows = []
        for (sid, ses, task), g in meta.groupby(["ID", "session", "task"]):
            idx = g.index.to_numpy()
            rows += recording_rows(mat[idx], f"{sid:02d}", g["treatment"].iloc[0], g["probe_response"].to_numpy(), groups, keep, cfg["state_centring"] == "recording")
        np.savez(out / f"supp_{ch}.npz", t=t_new, **participant_means(rows, conds))
        print(f"{ch}: {len(rows)} recording-condition traces")


def cache_rt(cfg: dict, keep: list, out: Path) -> None:
    """RT (ms) of the Go trials preceding each probe, by position (-n..-1)."""
    groups = cfg["groups"]; conds = groups["treatment"] + groups["state"]; n = cfg["rt_trials_before_probe"]
    d = pd.read_csv(REPO_ROOT / "data/processed/valid_trial_data.csv", low_memory=False,
                    usecols=["ID", "session", "task", "condition", "RT_space", "distance_to_segment_end", "probe_response"])
    ps = load_module(ANALYSIS_ROOT / "07_peripheral/stats/02_peripheral_signal_plots.py", "periph_sig")
    tr = ps.load_treatment(ps.TREATMENT_FILE)  # treatment from blinding.csv, never from the trial table
    d["ID"] = d["ID"].astype(int); d["session"] = d["session"].astype(str).str.lower()
    d = d[(d["condition"] == "go") & (d["distance_to_segment_end"] < n) & (d["RT_space"] > cfg["rt_min_s"])
          & d["probe_response"].isin(keep)].merge(tr, on=["ID", "session"], how="inner")
    d["pos"] = -(d["distance_to_segment_end"].astype(int) + 1)
    pos = np.arange(-n, 0); rows = []
    for (sid, ses, task), g in d.groupby(["ID", "session", "task"]):
        def trace(sel):
            m = g[sel].groupby("pos")["RT_space"].mean().reindex(pos) * 1000
            return m.to_numpy()
        rows.append((f"{sid:02d}", g["treatment"].iloc[0], trace(g["probe_response"].isin(keep))))
        for st in groups["state"]:
            if (g["probe_response"] == st).any():
                rows.append((f"{sid:02d}", st, trace(g["probe_response"] == st)))
    np.savez(out / "supp_rt.npz", t=pos, **participant_means(rows, conds))
    print(f"rt: {len(rows)} recording-condition traces")


def cache_erp(cfg: dict, keep: list, out: Path, sig: dict) -> None:
    """Per-participant ROI ERPs (µV) for every marker in signals.erp_markers."""
    import mne
    sys.path.insert(0, str(ANALYSIS_ROOT / "04_eeg" / "markers_analysis"))
    import make_signal_combined_plot as msp
    ecfg = msp.load_config(ANALYSIS_ROOT / sig["eeg_config"])
    rois_def = msp.load_rois_def(REPO_ROOT / "Analysis/04_eeg/junifer_markers/2.aggregate_probes/config.yaml")
    tmap = msp.load_treatment_assignment(REPO_ROOT); windows = msp.load_erp_windows(REPO_ROOT)
    groups = cfg["groups"]; conds = groups["treatment"] + groups["state"]
    markers = {}
    for mk in sig["erp_markers"]:
        mc = ecfg["markers"][mk]
        markers[mk] = (msp.resolve_roi_channels(mc["rois"], rois_def), mc.get("task_filter") or ecfg["tasks"])
    rows = {mk: [] for mk in markers}; times = None
    subjects = [d.name.replace("sub-", "") for d in sorted((REPO_ROOT / "data/features").glob("sub-*")) if d.is_dir()]
    for sub in subjects:
        for ses in ecfg["sessions"]:
            drug = tmap.get(sub, {}).get(ses)
            if drug is None:
                continue
            for task in ecfg["tasks"]:
                epo = REPO_ROOT / "data/derivatives" / f"sub-{sub}" / f"ses-{ses}" / "eeg" / f"sub-{sub}_ses-{ses}_task-{task}_desc-evoked_epo.fif"
                ev = epo.with_name(epo.stem.replace("_epo", "_epo_events") + ".tsv")
                if not (epo.exists() and ev.exists()):
                    continue
                ep = mne.read_epochs(str(epo), preload=True, verbose=False)
                evd = msp._parse_events_tsv(str(ev)); r2e = msp._match_events_to_epochs(evd, ep.events, ep.info["sfreq"])
                if not r2e:
                    continue
                if ep.info["sfreq"] != cfg["erp_sfreq"]:
                    ep = ep.resample(cfg["erp_sfreq"], verbose=False)
                    print(f"resampled sub-{sub} ses-{ses} {task} to {cfg['erp_sfreq']} Hz", flush=True)
                times = ep.times
                go = evd["distance_to_probe"].between(msp._ERP_DIST_MIN, msp._ERP_DIST_MAX) & (evd["trial_type"] == "go")
                data = ep.get_data()
                for mk, (roi, tasks) in markers.items():
                    picks = mne.pick_channels(ep.ch_names, include=roi, ordered=False)
                    if task not in tasks or len(picks) == 0:
                        continue
                    def avg(sel):
                        pos = sorted({r2e[r] for r in evd.index[sel] if r in r2e})
                        return data[pos][:, picks, :].mean(axis=(0, 1)) * 1e6 if pos else None
                    a = avg(go)
                    if a is not None:
                        rows[mk].append((sub, drug, a))
                    for st in groups["state"]:
                        a = avg(go & (evd["content"] == st))
                        if a is not None:
                            rows[mk].append((sub, st, a))
    for mk in markers:
        np.savez(out / f"supp_erp_{mk}.npz", t=times * 1000, window=np.array(windows[mk]) * 1000, **participant_means(rows[mk], conds))
        print(f"erp_{mk}: {len(rows[mk])} recording-condition traces", flush=True)


def main(stages: list[str]) -> None:
    """Write supp_*.npz caches into signals.cache_dir for the requested stages."""
    full = yaml.safe_load(open(ANALYSIS_ROOT / "09_paper_figures" / "config.yaml"))
    cfg = full["signals_supp"]; keep = full["state_order"]
    out = ANALYSIS_ROOT / full["signals"]["cache_dir"]; out.mkdir(parents=True, exist_ok=True)
    run = {"rt": lambda: cache_rt(cfg, keep, out), "peripheral": lambda: cache_peripheral(cfg, keep, out),
           "pupil": lambda: cache_pupil(cfg, keep, out), "pupil_bpd": lambda: cache_pupil_bpd(cfg, keep, out), "erp": lambda: cache_erp(cfg, keep, out, full["signals"])}
    if stages[:1] == ["pupil_bpd_one"]:   # array task: python cache_signals_supp.py pupil_bpd_one <task id>
        cache_pupil_bpd_one(cfg, keep, out, int(stages[1])); return
    for st in stages or list(run):
        run[st]()


if __name__ == "__main__":
    main(sys.argv[1:])
