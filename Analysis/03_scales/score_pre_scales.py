"""
Score pre-experiment psychometric scales from SurveyMonkey export.

Input : data/scales/escalas pre MW.xlsx
Output: data/scales/escalas_pre_puntuadas.csv

Scales scored
-------------
STAI-E   : State Anxiety Inventory (20 items, sum 20–80; higher = more anxious)
PANAS    : Positive and Negative Affect Schedule (10 PA + 10 NA items, sum 10–50 each)
PSS-14   : Perceived Stress Scale — 14 items (sum 0–56; higher = more stressed)
GSQS-15  : Groningen Sleep Quality Scale — 15 items (sum 15–90; higher = worse sleep)

Usage
-----
conda run -n eeg python Analysis/03_scales/score_pre_scales.py
"""

# === Imports ===
import os
import git
import pandas as pd

# === Configuration ===
project_root = git.Repo(".", search_parent_directories=True).working_tree_dir

INPUT_FILE  = os.path.join(project_root, "data", "scales", "escalas pre MW.xlsx")
OUTPUT_FILE = os.path.join(project_root, "data", "scales", "escalas_pre_puntuadas.csv")

# Column ranges (inclusive start, exclusive end) — SurveyMonkey 0-indexed
COL_ID      = 9
COL_SESSION = (10, 12)   # col 10 = A, col 11 = B (one-hot)
COL_STAI_E  = (12, 92)
COL_PANAS   = (92, 192)
COL_PSS     = (192, 262)
COL_GSQS    = (262, 352)

# Response option maps (value stored in data cell → numeric score)
STAI_E_MAP = {"Nada": 1, "Un poco": 2, "Bastante": 3, "Mucho": 4}

PANAS_MAP = {
    "Muy ligeramente o nada en absoluto": 1,
    "Un poco": 2,
    "Moderadamente": 3,
    "Bastante": 4,
    "Extremadamente": 5,
}

PSS_MAP = {
    "Nunca": 0,
    "Casi Nunca": 1,
    "De vez en cuando": 2,
    "A menudo": 3,
    "Muy a menudo": 4,
}

GSQS_MAP = {
    "Totalmente en Desacuerdo": 1,
    "En Desacuerdo": 2,
    "Algo en Desacuerdo": 3,
    "Algo de Acuerdo": 4,
    "De Acuerdo": 5,
    "Totalmente de Acuerdo": 6,
}

# STAI-E: items with positive content → reversed (score = 5 - raw)
# Standard Spielberger numbering: items 1,2,5,8,10,11,15,16,19,20
STAI_E_ITEMS = [
    # (text_fragment, is_reversed)
    ("Me siento calmado",              True),
    ("Me siento seguro",               True),
    ("Estoy tenso",                    False),
    ("Me siento disgustado",           False),
    ("a mis anchas",                   True),
    ("Me siento alterado",             False),
    ("preocupado por algún posible",   False),
    ("Me siento satisfecho",           True),
    ("Me siento asustado",             False),
    ("Me siento cómodo",               True),
    ("Tengo confianza",                True),
    ("Me siento nervioso",             False),
    ("Me siento agitado",              False),
    ("Me siento indeciso",             False),
    ("Me siento tranquilo",            True),
    ("a gusto",                        True),
    ("Estoy preocupado",               False),
    ("Me siento aturdido",             False),
    ("Me siento equilibrado",          True),
    ("Me siento bien",                 True),
]

# PANAS: Positive Affect items (PA) and Negative Affect items (NA)
PANAS_PA_ITEMS = [
    "Interesado", "Excitado", "Fuerte", "Entusiasmado", "Orgulloso",
    "Alerta", "Inspirado", "Decidido", "Atento", "Activo",
]
PANAS_NA_ITEMS = [
    "Afligido", "Disgustado", "Culpable", "Asustado", "Hostil",
    "Irritable", "Avergonzado", "Nervioso", "Intranquilo", "Temeroso",
]

# PSS-14: reversed items are positively-worded coping statements (items 4,5,6,7,9,10,13)
PSS_ITEMS = [
    # (text_fragment, is_reversed)
    ("ha estado afectado",                 False),
    ("incapaz de controlar",               False),
    ("nervioso o estresado",               False),
    ("manejado",                           True),   # "ha manejado con éxito"
    ("afrontado efectivamente",            True),
    ("ha estado seguro sobre su capacidad",True),
    ("cosas le van bien",                  True),
    ("no podía afrontar",                  False),
    ("controlar las dificultades",         True),
    ("sentido al control",                 True),
    ("ha estado enfadado",                 False),
    ("ha pensado sobre las cosas",         False),
    ("controlar la forma de pasar",        True),
    ("las dificultades se acumulan",       False),
]

# GSQS-15: reversed items describe good sleep (higher raw = good → needs reversal so high=bad)
GSQS_ITEMS = [
    # (text_fragment, is_reversed)
    ("dormí profundamente",                True),
    ("dormí mal",                          False),
    ("tardé más de media hora",            False),
    ("despertado varias veces",            False),
    ("sentía cansado",                     False),
    ("no dormí lo suficiente",             False),
    ("levantado en mitad",                 False),
    ("sentido descansado",                 True),
    ("sólo dormí un par",                  False),
    ("dormido bien",                       True),
    ("pegado ojo",                         False),
    ("costado quedarme dormido",           True),
    ("Después de despertarme",             False),
    ("dado vueltas y vueltas",             False),
    ("dormir más de 5 horas",              False),
]


# === Helper functions ===

def load_surveymonkey_xlsx(filepath: str) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Load SurveyMonkey XLSX export with double-header format.

    Parameters
    ----------
    filepath : str
        Path to the .xlsx file.

    Returns
    -------
    questions : pd.Series
        Row 0 — question text (forward-filled across matrix columns).
    options : pd.Series
        Row 1 — full option label (e.g., "item text - option text").
    data : pd.DataFrame
        Rows 2+ — participant responses, reset-indexed.
    """
    df_raw = pd.read_excel(filepath, header=None, dtype=str)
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
        Row 1 of the SurveyMonkey export (option labels).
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
    """Return the first non-NaN value in each row across the given columns.

    SurveyMonkey encodes one-hot selections: the selected column contains the
    option label text; all other columns are NaN.

    Parameters
    ----------
    data : pd.DataFrame
        Participant response data (rows = participants, cols = all survey columns).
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
        Mapping from option label text to numeric score.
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


def score_scale(
    data: pd.DataFrame,
    options: pd.Series,
    item_list: list[tuple[str, bool]],
    option_map: dict[str, int | float],
    max_score: int,
    col_range: tuple[int, int],
) -> pd.Series:
    """Score a complete scale by summing scored items.

    Parameters
    ----------
    data : pd.DataFrame
        Participant response data.
    options : pd.Series
        Row 1 option labels.
    item_list : list of (fragment, is_reversed) tuples
        Each entry identifies one item by text fragment.
    option_map : dict
        Option label → numeric score.
    max_score : int
        Maximum raw score per item (used for reversal).
    col_range : tuple[int, int]
        (col_start, col_end) to scope the search.

    Returns
    -------
    pd.Series
        Total scale score per participant (NaN when all items missing).
    """
    item_scores = []
    for fragment, is_reversed in item_list:
        cols = find_item_cols(options, fragment, col_range[0], col_range[1])
        assert len(cols) > 0, (
            f"No columns found for fragment '{fragment}' "
            f"in range {col_range}"
        )
        item_scores.append(
            score_item(data, cols, option_map, reverse=is_reversed, max_score=max_score)
        )
    return pd.concat(item_scores, axis=1).sum(axis=1, min_count=1)


# === Main ===

def main() -> None:
    """Load, score, validate, and save pre-experiment scale data."""
    questions, options, data = load_surveymonkey_xlsx(INPUT_FILE)

    out = pd.DataFrame()

    # --- Identifiers ---
    out["subject_id"] = data.iloc[:, COL_ID].str.strip()
    out["session"]    = extract_selected_value(data, list(range(*COL_SESSION)))

    # --- STAI-E ---
    out["STAI_E"] = score_scale(
        data, options, STAI_E_ITEMS, STAI_E_MAP,
        max_score=4, col_range=COL_STAI_E,
    )

    # --- PANAS ---
    def _panas_subscale(item_names: list[str]) -> pd.Series:
        item_scores = []
        for name in item_names:
            cols = find_item_cols(options, name, *COL_PANAS)
            assert len(cols) > 0, f"No PANAS columns found for '{name}'"
            item_scores.append(score_item(data, cols, PANAS_MAP))
        return pd.concat(item_scores, axis=1).sum(axis=1, min_count=1)

    out["PANAS_PA"] = _panas_subscale(PANAS_PA_ITEMS)
    out["PANAS_NA"] = _panas_subscale(PANAS_NA_ITEMS)

    # --- PSS-14 ---
    out["PSS_total"] = score_scale(
        data, options, PSS_ITEMS, PSS_MAP,
        max_score=4, col_range=COL_PSS,
    )

    # --- GSQS-15 ---
    out["GSQS_15"] = score_scale(
        data, options, GSQS_ITEMS, GSQS_MAP,
        max_score=6, col_range=COL_GSQS,
    )

    # --- Plausibility checks ---
    checks = {
        "STAI_E":   (20, 80),
        "PANAS_PA": (10, 50),
        "PANAS_NA": (10, 50),
        "PSS_total": (0, 56),
        "GSQS_15":  (15, 90),
    }
    for col, (lo, hi) in checks.items():
        observed_min = out[col].min()
        observed_max = out[col].max()
        assert observed_min >= lo, f"{col} min {observed_min} < expected {lo}"
        assert observed_max <= hi, f"{col} max {observed_max} > expected {hi}"
        print(f"{col}: min={observed_min:.1f}, max={observed_max:.1f}  (expected {lo}–{hi})")

    out.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(out)} rows × {len(out.columns)} columns → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
