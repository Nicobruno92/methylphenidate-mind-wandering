"""Tests for per-marker normalize override in run_lmm_for_markers pipelines."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "Analysis" / "05_behavioral"))

from utils.stats import run_stepped_lmm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_probe_df(n_subjects: int = 12, marker_mean: float = 50.0) -> pd.DataFrame:
    """Minimal probe-level DataFrame satisfying run_stepped_lmm requirements."""
    rng = np.random.default_rng(0)
    rows = []
    for sid in range(1, n_subjects + 1):
        treatment = "Placebo" if sid % 2 == 0 else "Methylphenidate"
        for sess in ["a", "b"]:
            for task in ["sartvisual", "sartauditiva"]:
                for state in ["on-task", "spontaneous", "blank"]:
                    for _ in range(4):
                        rows.append({
                            "ID": sid,
                            "session": sess,
                            "task": task,
                            "probe_response": state,
                            "treatment": treatment,
                            "marker": marker_mean + rng.normal(0, 5),
                        })
    return pd.DataFrame(rows)


_BASE_LMM_CONFIG = {
    "model": "lmm",
    "stepped_formulas": [
        {"name": "M0_treatment", "formula": "{measure}_norm ~ treatment + task"},
        {"name": "M0_mindstate", "formula": "{measure}_norm ~ mental_state + task"},
        {"name": "M1_additive",  "formula": "{measure}_norm ~ treatment + mental_state + task"},
    ],
    "random_effects": "~1",
    "groups": "ID",
    "optimizer": "powell",
    "correction_method": "bonferroni",
    "key_mental_states": ["on-task", "spontaneous", "blank"],
}


# ---------------------------------------------------------------------------
# Config dispatch logic (the inline pattern used in run_lmm_for_markers)
# ---------------------------------------------------------------------------

def _resolve_lmm_cfg(base_config: dict, marker: dict) -> dict:
    """Reproduce the per-marker config dispatch used in the pipeline scripts."""
    if "normalize" in marker:
        return {**base_config, "normalize": marker["normalize"]}
    return base_config


class TestPerMarkerNormalizeDispatch:
    def test_marker_with_false_overrides_global(self):
        base = {**_BASE_LMM_CONFIG, "normalize": "global"}
        marker = {"name": "fixation_location_rate", "label": "loc", "normalize": False}
        cfg = _resolve_lmm_cfg(base, marker)
        assert cfg["normalize"] is False

    def test_marker_without_normalize_inherits_global(self):
        base = {**_BASE_LMM_CONFIG, "normalize": "global"}
        marker = {"name": "fixation_n", "label": "n fixations"}
        cfg = _resolve_lmm_cfg(base, marker)
        assert cfg["normalize"] == "global"

    def test_marker_can_set_global_explicitly(self):
        base = {**_BASE_LMM_CONFIG, "normalize": False}
        marker = {"name": "fixation_n", "label": "n", "normalize": "global"}
        cfg = _resolve_lmm_cfg(base, marker)
        assert cfg["normalize"] == "global"

    def test_base_config_not_mutated(self):
        base = {**_BASE_LMM_CONFIG, "normalize": "global"}
        marker = {"name": "fixation_location_rate", "normalize": False}
        _ = _resolve_lmm_cfg(base, marker)
        assert base["normalize"] == "global"


class TestNormalizeFunctional:
    """Verify that normalize=False vs 'global' produce different coefficient scales."""

    def test_false_intercept_near_raw_mean(self):
        df = _make_probe_df(marker_mean=50.0)
        cfg = {**_BASE_LMM_CONFIG, "normalize": False}
        results, _ = run_stepped_lmm(df, "marker", cfg)
        assert not results.empty
        intercept_row = results[
            (results["model"] == "M0_treatment") & (results["coefficient"] == "Intercept")
        ]
        assert not intercept_row.empty
        intercept_val = float(intercept_row["estimate"].iloc[0])
        assert abs(intercept_val - 50.0) < 15.0, (
            f"With normalize=False, intercept should be near raw mean 50, got {intercept_val:.2f}"
        )

    def test_global_intercept_near_zero(self):
        df = _make_probe_df(marker_mean=50.0)
        cfg = {**_BASE_LMM_CONFIG, "normalize": "global"}
        results, _ = run_stepped_lmm(df, "marker", cfg)
        assert not results.empty
        intercept_row = results[
            (results["model"] == "M0_treatment") & (results["coefficient"] == "Intercept")
        ]
        assert not intercept_row.empty
        intercept_val = float(intercept_row["estimate"].iloc[0])
        assert abs(intercept_val) < 1.0, (
            f"With normalize='global', intercept should be near 0, got {intercept_val:.2f}"
        )
