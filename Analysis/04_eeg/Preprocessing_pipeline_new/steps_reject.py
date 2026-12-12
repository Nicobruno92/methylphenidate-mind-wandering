"""Epoch rejection helpers (AutoReject + fallback)."""

from typing import List, Tuple, Optional, Sequence, Union

import numpy as np
import mne
from autoreject import AutoReject, get_rejection_threshold
from sklearn.model_selection import KFold

def run_autoreject(
    epochs: mne.Epochs,
    cv: int,
    random_state: int,
    logger,
    log_prefix: str,
    n_jobs: int = 1,
    thresh_method: Optional[str] = None,
    n_interpolate: Optional[Sequence[int]] = None,
    n_consensus: Optional[Sequence[float]] = None,
    picks: Optional[Union[str, Sequence[str]]] = None,
) -> Tuple[mne.Epochs, List[int]]:
    """Run AutoReject deterministically.
    
    Parameters
    ----------
    epochs : mne.Epochs
        Input epochs to clean
    cv : int
        Cross-validation folds for AutoReject
    random_state : int
        Random seed for reproducibility
    logger : LogPreprocessingDetails
        Logger instance for recording details
    log_prefix : str
        Prefix for logging entries
    n_jobs : int
        Number of parallel jobs (default: 1)
    thresh_method : Optional[str]
        Method to determine rejection thresholds. Typical options are
        'bayesian_optimization' or 'random_search'.
    n_interpolate : Optional[Sequence[int]]
        Candidate numbers of channels to interpolate.
    n_consensus : Optional[Sequence[float]]
        Candidate consensus proportions for deciding rejection (0-1).
    picks : Optional[Union[str, Sequence[str]]]
        Channels to include. Use 'eeg' to pick EEG channels, or provide a
        list of channel names/indices.
        
    Returns
    -------
    Tuple[mne.Epochs, List[int]]
        Cleaned epochs and list of rejected epoch indices
        
    Raises
    ------
    RuntimeError
        If AutoReject fails to process the epochs
    """
    n_before = len(epochs.events)
    
    # Validate minimum epochs for cross-validation
    cv_original = cv
    if n_before < cv:
        print(
            f"[WARNING] Too few epochs ({n_before}) for cv={cv}. "
            f"Adjusting cv to {n_before} folds."
        )
        cv = max(2, n_before)  # Minimum 2 folds for CV
        if logger is not None:
            logger.log_detail(f"{log_prefix}_autoreject_cv_adjusted", True)
            logger.log_detail(f"{log_prefix}_autoreject_cv_original", cv_original)
            logger.log_detail(f"{log_prefix}_autoreject_cv_adjusted_to", cv)
    
    # If still too few epochs, skip AutoReject entirely
    if n_before < 2:
        print(
            f"[WARNING] Only {n_before} epoch(s) available. "
            "Skipping AutoReject - returning epochs unchanged."
        )
        if logger is not None:
            logger.log_detail(f"{log_prefix}_autoreject_skipped", True)
            logger.log_detail(f"{log_prefix}_autoreject_skip_reason", f"Too few epochs: {n_before}")
        return epochs, []
    
    print(
        "Running AutoReject with cv="
        f"{cv}, random_state={random_state}, n_jobs={n_jobs}, "
        f"thresh_method={thresh_method}, n_interpolate={n_interpolate}, "
        f"n_consensus={n_consensus}, picks={picks}"
    )
    # Resolve picks
    resolved_picks = None
    if picks is not None:
        if isinstance(picks, str):
            if picks.lower() == "eeg":
                resolved_picks = mne.pick_types(
                    epochs.info, meg=False, eeg=True, eog=False, stim=False
                )
            else:
                resolved_picks = mne.pick_channels(
                    epochs.ch_names, include=[picks]
                )
        elif isinstance(picks, (list, tuple)):
            if all(isinstance(p, int) for p in picks):
                resolved_picks = list(picks)
            else:
                resolved_picks = mne.pick_channels(
                    epochs.ch_names, include=list(picks)
                )

    # Use KFold instead of integer to avoid stratified CV by event type
    # This prevents errors when some event types only appear once
    cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    ar = AutoReject(
        cv=cv_splitter,
        random_state=random_state,
        n_jobs=n_jobs,
        thresh_method=(
            thresh_method
            if thresh_method is not None
            else 'bayesian_optimization'
        ),
        n_interpolate=(
            n_interpolate if n_interpolate is not None else [1, 4, 8, 16]
        ),
        consensus=n_consensus if n_consensus is not None else None,
        picks=resolved_picks,
    )
    epochs_clean = ar.fit_transform(epochs)
    n_after = len(epochs_clean.events)

    # Get rejection threshold for logging
    reject_thr = get_rejection_threshold(epochs)
    if logger is not None:
        logger.log_detail(f"{log_prefix}_autoreject_threshold", reject_thr)

    # Diagnostic: report the (κ, ρ) AR selected and threshold distribution.
    # When AR rejects a suspiciously high fraction of epochs across subjects,
    # this lets us see whether it picked a strict consensus / low τ or whether
    # the data itself drives the rejections.
    chosen_consensus = getattr(ar, "consensus_", None)
    chosen_n_interp = getattr(ar, "n_interpolate_", None)
    threshes = getattr(ar, "threshes_", None)
    thr_summary = None
    if isinstance(threshes, dict) and len(threshes) > 0:
        thr_arr = np.asarray(list(threshes.values()), dtype=float)
        thr_summary = {
            "n_channels": int(thr_arr.size),
            "p10_uv": float(np.percentile(thr_arr, 10) * 1e6),
            "median_uv": float(np.median(thr_arr) * 1e6),
            "p90_uv": float(np.percentile(thr_arr, 90) * 1e6),
        }
    print(
        f"  [AR DIAG] consensus_={chosen_consensus} "
        f"n_interpolate_={chosen_n_interp}"
    )
    if thr_summary is not None:
        print(
            "  [AR DIAG] τ per-channel (µV): "
            f"p10={thr_summary['p10_uv']:.1f}, "
            f"median={thr_summary['median_uv']:.1f}, "
            f"p90={thr_summary['p90_uv']:.1f} "
            f"(n_channels={thr_summary['n_channels']})"
        )
    print(
        f"  [AR DIAG] picks={'eeg-only' if resolved_picks is not None else 'default(None)'} "
        f"n_picks={(len(resolved_picks) if resolved_picks is not None else 'n/a')}"
    )
    if logger is not None:
        # consensus_ / n_interpolate_ come back as dict (ch_type → value) in
        # autoreject ≥0.4. Cast to JSON-friendly primitives without losing
        # the per-type structure when present.
        def _coerce(v):
            if isinstance(v, dict):
                return {str(k): float(vv) for k, vv in v.items()}
            if v is None:
                return None
            return float(v)

        logger.log_detail(
            f"{log_prefix}_autoreject_consensus_chosen",
            _coerce(chosen_consensus),
        )
        logger.log_detail(
            f"{log_prefix}_autoreject_n_interpolate_chosen",
            _coerce(chosen_n_interp),
        )
        if thr_summary is not None:
            logger.log_detail(
                f"{log_prefix}_autoreject_thresh_uv_summary", thr_summary
            )

    # Actual rejected epoch indices: epochs in the AR input that are not
    # present in the AR output. NOTE: epochs.selection indexes into the
    # ORIGINAL events array (the full set of triggers in the raw, before
    # event filtering / annotation rejection at construct time), not into
    # range(n_before). Comparing against range(n_before) silently turns
    # construct-time drops into "AR rejections" and inflates the count by
    # the number of go/nogo-filtered or BAD-annotated triggers — that was
    # the source of the apparent ~67% AR rejection regression on evoked.
    input_selection = list(epochs.selection)
    kept_selection = set(epochs_clean.selection)
    rejected_indices = [
        i for i, sel in enumerate(input_selection)
        if sel not in kept_selection
    ]
    n_rejected = len(rejected_indices)

    print(
        "AutoReject completed: "
        f"{n_before} → {n_after} epochs ({n_rejected} rejected)"
    )
    return epochs_clean, rejected_indices



