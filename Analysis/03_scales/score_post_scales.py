"""
Score post-experiment psychometric scales from SurveyMonkey export.

Input : data/scales/escalas Post MW.csv
Output: data/scales/escalas_post_puntuadas.csv

Scales scored
-------------
IMI (Intrinsic Motivation Inventory) — adapted version, 3 subscales:
  IMI_enjoyment : Interest/Enjoyment     (5 items, mean 1–7)
  IMI_value     : Value/Usefulness       (7 items, mean 1–7)
  IMI_choice    : Perceived Choice       (5 items, mean 1–7)

DEQ (Drug Effects Questionnaire) — 5 items, VAS 0–100:
  DEQ_feel    : Feel any drug effect
  DEQ_high    : Feel high / drugged
  DEQ_dislike : Dislike effects
  DEQ_like    : Like effects
  DEQ_more    : Want more

References
----------
IMI: Ryan (1982); McAuley, Duncan & Tammen (1989) RQES 60:48–58
DEQ: Morean et al. (2013) Psychopharmacology 227:177–192

Usage
-----
conda run -n eeg python Analysis/03_scales/score_post_scales.py
"""

# === Imports ===
import os
import git
import pandas as pd

# === Configuration ===
project_root = git.Repo(".", search_parent_directories=True).working_tree_dir

INPUT_FILE  = os.path.join(project_root, "data", "scales", "escalas Post MW.csv")
OUTPUT_FILE = os.path.join(project_root, "data", "scales", "escalas_post_puntuadas.csv")

# Column ranges (inclusive start, exclusive end) — SurveyMonkey 0-indexed
COL_ID      = 9
COL_SESSION = (10, 12)   # col 10 = A, col 11 = B (one-hot)
COL_IMI     = (12, 131)
COL_DEQ     = (131, 136)

# IMI 7-point response map
# Endpoints are labeled; middle options carry their numeric label as text
IMI_MAP = {
    "No es cierto en absoluto": 1,
    "2": 2,
    "3": 3,
    "Algo cierto": 4,
    "5": 5,
    "6": 6,
    "Muy cierto": 7,
}

# IMI subscale definitions: (text_fragment, is_reversed)
# Higher score = more of the construct; reversed items have negative polarity
IMI_ENJOYMENT_ITEMS = [
    ("Este proyecto fue divertido",            False),
    ("Disfruté mucho haciendo",                False),
    ("fue un proyecto muy aburrido",           True),
    ("fue muy interesante",                    False),
    ("como muy agradable",                     False),
]

IMI_VALUE_ITEMS = [
    ("útil para mejorar la concentración",     False),
    ("un proyecto importante",                 False),
    ("mejorar mis hábitos de estudio",         False),
    ("algo útil",                              False),  # "porque creo que es algo útil"
    ("fue beneficioso para mí",                False),
    ("ayudarme a mejorar en mis estudios",     False),
    ("tiene valor para mí",                    False),  # "porque tiene valor para mí"
]

IMI_CHOICE_ITEMS = [
    ("voluntariamente",                        False),
    ("no tuve elección",                       True),
    ("porque quería hacerlo",                  False),
    ("fue mi elección",                        False),
    ("no era mi elección",                     True),
]


# === Helper functions ===

def load_surveymonkey_csv(filepath: str) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Load SurveyMonkey CSV export with double-header format.

    Parameters
    ----------
    filepath : str
        Path to the .csv file.

    Returns
    -------
    questions : pd.Series
        Row 0 — question text.
    options : pd.Series
        Row 1 — full option label (e.g., "item text - option text").
    data : pd.DataFrame
        Rows 2+ — participant responses, reset-indexed.
    """
    df_raw = pd.read_csv(filepath, header=None, dtype=str)
    questions = df_raw.iloc[0]
    options   = df_raw.iloc[1]
    data      = df_raw.iloc[2:].reset_index(drop=True)
    return questions, options, data


def find_item_cols(
    options: pd.Series,
    fragment: str,
    col_start: int = 0,
    col_end: int | None = None,
) -> list[int]:
    """Return column indices whose option label contains *fragment*.

    Parameters
    ----------
    options : pd.Series
        Row 1 of the SurveyMonkey export.
    fragment : str
        Substring to search for (case-sensitive).
    col_start, col_end : int
        Search range (inclusive start, exclusive end).

    Returns
    -------
    list[int]
        Sorted list of matching column indices.
    """
    end = col_end if col_end is not None else len(options)
    return [i for i in range(col_start, end) if fragment in str(options.iloc[i])]


def extract_selected_value(data: pd.DataFrame, col_indices: list[int]) -> pd.Series:
    """Return the first non-NaN value across one-hot columns per row.

    Parameters
    ----------
    data : pd.DataFrame
        Participant response data.
    col_indices : list[int]
        Indices of the one-hot column group for a single item.

    Returns
    -------
    pd.Series
        Selected option label text per participant (pd.NA when unanswered).
    """
    subset = data.iloc[:, col_indices]

    def _first_non_nan(row: pd.Series):
        vals = row.dropna()
        return vals.iloc[0] if len(vals) > 0 else pd.NA

    return subset.apply(_first_non_nan, axis=1)


def score_item(
    data: pd.DataFrame,
    col_indices: list[int],
    option_map: dict[str, int | float],
    reverse: bool = False,
    max_score: int | None = None,
) -> pd.Series:
    """Score a single survey item from its one-hot columns.

    Parameters
    ----------
    data : pd.DataFrame
        Participant response data.
    col_indices : list[int]
        One-hot column group for this item.
    option_map : dict
        Option label text → numeric score.
    reverse : bool
        If True, apply reverse scoring: reversed = max_score + 1 - score.
    max_score : int, optional
        Required when *reverse* is True.

    Returns
    -------
    pd.Series
        Numeric item score per participant (NaN when unanswered).
    """
    selected = extract_selected_value(data, col_indices)
    scores   = pd.to_numeric(selected.map(option_map), errors="coerce")
    if reverse:
        assert max_score is not None, "max_score required for reverse scoring"
        scores = max_score + 1 - scores
    return scores


def score_subscale_mean(
    data: pd.DataFrame,
    options: pd.Series,
    item_list: list[tuple[str, bool]],
    option_map: dict[str, int | float],
    max_score: int,
    col_range: tuple[int, int],
) -> pd.Series:
    """Score a subscale as the mean of its items.

    Mean scoring is standard for IMI subscales (Ryan 1982).
    Returns NaN when all items for a participant are missing.

    Parameters
    ----------
    data : pd.DataFrame
        Participant response data.
    options : pd.Series
        Row 1 option labels.
    item_list : list of (fragment, is_reversed)
        Each entry identifies one item by text fragment.
    option_map : dict
        Option label → numeric score.
    max_score : int
        Maximum raw score per item (used for reversal).
    col_range : tuple[int, int]
        (col_start, col_end) to scope the fragment search.

    Returns
    -------
    pd.Series
        Mean subscale score per participant.
    """
    item_scores = []
    for fragment, is_reversed in item_list:
        cols = find_item_cols(options, fragment, col_range[0], col_range[1])
        assert len(cols) > 0, (
            f"No columns found for fragment '{fragment}' in range {col_range}"
        )
        item_scores.append(
            score_item(data, cols, option_map, reverse=is_reversed, max_score=max_score)
        )
    matrix = pd.concat(item_scores, axis=1)
    # mean() returns NaN for all-NaN rows by default — no min_count needed
    return matrix.mean(axis=1)


# === Main ===

def main() -> None:
    """Load, score, validate, and save post-experiment scale data."""
    questions, options, data = load_surveymonkey_csv(INPUT_FILE)

    out = pd.DataFrame()

    # --- Identifiers ---
    out["subject_id"] = data.iloc[:, COL_ID].str.strip()
    out["session"]    = extract_selected_value(data, list(range(*COL_SESSION)))

    # --- IMI subscales (mean of items, 7-point scale) ---
    out["IMI_enjoyment"] = score_subscale_mean(
        data, options, IMI_ENJOYMENT_ITEMS, IMI_MAP,
        max_score=7, col_range=COL_IMI,
    )
    out["IMI_value"] = score_subscale_mean(
        data, options, IMI_VALUE_ITEMS, IMI_MAP,
        max_score=7, col_range=COL_IMI,
    )
    out["IMI_choice"] = score_subscale_mean(
        data, options, IMI_CHOICE_ITEMS, IMI_MAP,
        max_score=7, col_range=COL_IMI,
    )

    # --- DEQ (VAS 0–100, open-ended numeric) ---
    deq_cols = {
        "DEQ_feel":    131,
        "DEQ_high":    132,
        "DEQ_dislike": 133,
        "DEQ_like":    134,
        "DEQ_more":    135,
    }
    for col_name, col_idx in deq_cols.items():
        out[col_name] = pd.to_numeric(data.iloc[:, col_idx], errors="coerce")

    # --- Plausibility checks ---
    checks = {
        "IMI_enjoyment": (1.0, 7.0),
        "IMI_value":     (1.0, 7.0),
        "IMI_choice":    (1.0, 7.0),
        "DEQ_feel":      (0.0, 100.0),
        "DEQ_high":      (0.0, 100.0),
        "DEQ_dislike":   (0.0, 100.0),
        "DEQ_like":      (0.0, 100.0),
        "DEQ_more":      (0.0, 100.0),
    }
    for col, (lo, hi) in checks.items():
        observed_min = out[col].min()
        observed_max = out[col].max()
        assert observed_min >= lo, f"{col} min {observed_min} < expected {lo}"
        assert observed_max <= hi, f"{col} max {observed_max} > expected {hi}"
        print(f"{col}: min={observed_min:.2f}, max={observed_max:.2f}  (expected {lo}–{hi})")

    out.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(out)} rows × {len(out.columns)} columns → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
