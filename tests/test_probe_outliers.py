"""Unit tests for probe-level and participant-level outlier removal utilities."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "Analysis" / "05_behavioral"))

from utils.data_loading import detect_outliers, remove_probe_outliers, remove_participant_outliers


def _series_with_outlier():
    """50 zeros + one clear outlier at 10 (z ≈ 7 >> 3.0)."""
    return pd.Series([0.0] * 50 + [10.0])


class TestDetectOutliers:
    def test_zscore_flags_extremes(self):
        s = _series_with_outlier()
        mask = detect_outliers(s, "zscore", 3.0)
        assert bool(mask.iloc[-1])
        assert int(mask.iloc[:-1].sum()) == 0

    def test_iqr_flags_extremes(self):
        s = _series_with_outlier()
        mask = detect_outliers(s, "iqr", 1.5)
        assert bool(mask.iloc[-1])

    def test_modified_zscore_flags_extremes(self):
        # Use spread data so MAD > 0; extreme at 1000 is ~54 modified-z units away
        s = pd.Series(list(range(50)) + [1000])
        mask = detect_outliers(s, "modified_zscore", 3.5)
        assert bool(mask.iloc[-1])

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown outlier method"):
            detect_outliers(pd.Series([1.0, 2.0]), "banana", 3.0)


class TestRemoveProbeOutliers:
    def test_none_method_returns_original(self):
        df = pd.DataFrame({"marker": [1.0, 2.0, 3.0], "ID": [1, 1, 1]})
        filtered, n = remove_probe_outliers(df, "marker", "none", 3.0)
        assert n == 0
        assert len(filtered) == len(df)

    def test_global_removes_outlier_row(self):
        # 50 zeros + 1 extreme; global zscore should flag the last row
        values = [0.0] * 50 + [10.0]
        ids = [1] * 51
        df = pd.DataFrame({"marker": values, "ID": ids})
        filtered, n = remove_probe_outliers(df, "marker", "zscore", 3.0, scope="global")
        assert n == 1
        assert 10.0 not in filtered["marker"].values

    def test_within_subject_scope(self):
        # 3 subjects × 10 probes; last probe of subject 3 is an extreme within that subject
        df = pd.DataFrame({
            "marker": [0.0] * 10 + [0.0] * 10 + [0.0] * 9 + [10.0],
            "ID": [1] * 10 + [2] * 10 + [3] * 10,
        })
        filtered, n = remove_probe_outliers(df, "marker", "zscore", 2.5, scope="within_subject")
        assert n >= 1
        assert 10.0 not in filtered["marker"].values

    def test_unknown_scope_raises(self):
        df = pd.DataFrame({"marker": [1.0, 2.0, 3.0], "ID": [1, 1, 1]})
        with pytest.raises(ValueError, match="Unknown outlier scope"):
            remove_probe_outliers(df, "marker", "zscore", 3.0, scope="per_galaxy")


class TestRemoveParticipantOutliers:
    def test_removes_low_probe_subject(self):
        # Subject 2 has only 2 probes (< min_probes=3)
        df = pd.DataFrame({
            "marker": [1.0, 1.1, 1.2, 2.0, 2.1],
            "ID": [1, 1, 1, 2, 2],
        })
        filtered, excluded = remove_participant_outliers(
            df, "marker", exclusion_sd=3.0, min_probes=3
        )
        assert 2 in excluded
        assert 1 not in excluded

    def test_removes_extreme_mean_subject(self):
        # 15 normal subjects (mean≈0) + 1 extreme (mean=100)
        # grand_SD ≈ 25 → |100-6| = 94 >> 2.5*25 = 62.5, so subject 16 is excluded
        rows = []
        for subj in range(1, 16):
            for _ in range(5):
                rows.append((subj, 0.0))
        for _ in range(5):
            rows.append((16, 100.0))
        df = pd.DataFrame(rows, columns=["ID", "marker"])
        filtered, excluded = remove_participant_outliers(
            df, "marker", exclusion_sd=2.5, min_probes=3
        )
        assert 16 in excluded
        assert all(s not in excluded for s in range(1, 16))

    def test_no_exclusions_when_all_valid(self):
        df = pd.DataFrame({
            "marker": [1.0, 1.1, 1.2, 1.0, 1.1, 1.2],
            "ID": [1, 1, 1, 2, 2, 2],
        })
        filtered, excluded = remove_participant_outliers(
            df, "marker", exclusion_sd=3.0, min_probes=3
        )
        assert excluded == []
        assert len(filtered) == len(df)
