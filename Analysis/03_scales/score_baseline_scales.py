"""
Score baseline psychometric scales from the Wandering Mind SurveyMonkey export.

Input:  data/scales/escalas basales MW.csv  (SurveyMonkey double-header format)
Output: data/scales/escalas_basales_puntuadas.csv

Scales scored
-------------
Demographics, clinical history, and substance use → clean coded variables
BFI    : Big Five Inventory (5 subscales, mean per subscale)
BDI    : Beck Depression Inventory II (sum, 0–63)
STAI-R : State-Trait Anxiety Inventory – Trait (sum, 20–80)
TAS    : Tellegen Absorption Scale (sum of binary items, 0–34)
MWQ    : Mind-Wandering Questionnaire (mean, 1–6)
SRIS   : Self-Reflection and Insight Scale (SR mean + IN mean, 1–6)
ADHD   : Adult ADHD Rating Scale IV (inattention + hyperactivity sums, 0–27 each)
SSS    : Sensory Suggestibility Scale (total sum + 4 subscales)
RCTQ   : Racing and Crowded Thoughts Questionnaire (total + 3 subscales, 1–5)

Note: MAI and CFQ-MAL are listed in the protocol but absent from this data file.

Usage
-----
    conda activate eeg
    python Analysis/03_scales/score_baseline_scales.py
"""

import os

import git
import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURATION
# =============================================================================

project_root = git.Repo(".", search_parent_directories=True).working_tree_dir
INPUT_FILE = os.path.join(project_root, "data", "scales", "escalas basales MW.csv")
OUTPUT_FILE = os.path.join(
    project_root, "data", "scales", "escalas_basales_puntuadas.csv"
)

# Column ranges (inclusive) for each scale in the raw file — found from structure inspection.
# Confirmed against: row 0 (question anchors) and row 1 (option texts).
COL_RANGES = {
    "demographics": (9, 23),
    "clinical": (24, 104),
    "bfi": (105, 324),
    "bdi": (325, 414),
    "stai_r": (415, 494),
    "tas": (495, 562),
    "mwq": (563, 592),
    "sris": (593, 712),
    "adhd": (713, 784),
    "sss": (785, 894),
    "rctq": (895, 1064),
}

# =============================================================================
# RESPONSE OPTION MAPS
# =============================================================================

# BFI: 5-point agreement scale
LIKERT_5_BFI = {
    "En completo desacuerdo": 1,
    "En desacuerdo": 2,
    "Ni de acuerdo ni en desacuerdo": 3,
    "De acuerdo": 4,
    "Completamente de acuerdo": 5,
}

# STAI-R: 4-point frequency scale
FREQ_4_STAI = {
    "Casi nunca": 1,
    "Algunas veces": 2,
    "Frecuentemente": 3,
    "Casi siempre": 4,
}

# SRIS: 6-point agreement scale
LIKERT_6_SRIS = {
    "Totalmente en desacuerdo": 1,
    "Bastante en desacuerdo": 2,
    "Algo en desacuerdo": 3,
    "Algo de acuerdo": 4,
    "Bastante de acuerdo": 5,
    "Totalmente de acuerdo": 6,
}

# ADHD-RS: 4-point frequency scale (0-indexed per scale manual)
FREQ_4_ADHD = {
    "Nunca o casi nunca": 0,
    "Algunas veces": 1,
    "Frecuentemente": 2,
    "Muy frecuentemente": 3,
}

# SSS: 5-point frequency scale
FREQ_5_SSS = {
    "Casi nunca": 1,
    "Pocas veces": 2,
    "Unas veces sí otras veces no": 3,
    "Muchas veces": 4,
    "Casi siempre": 5,
}

# RCTQ: 5-point agreement scale
LIKERT_5_RCTQ = {
    "Totalmente en desacuerdo": 1,
    "En desacuerdo": 2,
    "Ni de acuerdo ni en desacuerdo": 3,
    "De acuerdo": 4,
    "Totalmente de acuerdo": 5,
}

# MWQ: 6-point frequency scale (endpoints labelled, midpoints numeric)
MWQ_6 = {
    "Casi nunca": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "Casi siempre": 6,
}

# Substance use: ordered by weekly/daily frequency (0 = never, 7 = multiple/day)
SUBSTANCE_FREQ_REGULAR = {
    "Ninguna de las anteriores": 0,
    "1 vez al mes": 1,
    "1 vez cada 15 días": 2,
    "1 o 2 veces a la semana": 3,
    "3 o 4 veces a la semana": 4,
    "5 o 6 veces a la semana": 5,
    "1 vez por día": 6,
    "Más de 1 vez por día": 7,
}

# For other substances / cognitive enhancers (different frequency options)
SUBSTANCE_FREQ_OTHER = {
    "1 vez al año": 1,
    "1 vez cada 6 meses": 2,
    "1 vez cada 2 meses": 3,
    "1 vez al mes": 4,
    "1 vez cada 15 días": 5,
    "1 vez por semana": 6,
    "Más de una vez por semana": 7,
    "1 vez por día": 8,
}

# Education ordinal mapping
EDUCATION_ORDINAL = {
    "Primario completo": 1,
    "Secundario completo": 2,
    "Terciario/Universitario incompleto": 3,
    "Terciario/Universitario completo": 4,
    "Posgrado/Doctorado incompleto": 5,
    "Posgrado/Doctorado completo": 6,
}

# =============================================================================
# SCALE ITEM DEFINITIONS
# =============================================================================

# BFI — item text fragments used to locate columns in the options row.
# Format in options row: "item_text - Likert_label"
# R = reverse-scored (max_score + 1 - score, with max=5)
BFI_EXTRAVERSION = {
    "A quien le gusta hablar": False,
    "Que es reservado/a": True,
    "Que está lleno/a de energía": False,
    "Que siempre genera mucho entusiasmo": False,
    "Que tiende a ser callado/a": True,
    "Que tiene una personalidad asertiva": False,
    "Que a veces es tímido/a e inhibido/a": True,
    "Que es sociable": False,
}
BFI_AGREEABLENESS = {
    "Que tiende siempre a encontrar fallas en los demás": True,
    "Que ayuda a los demás y no es egoísta": False,
    "Que empieza peleas con los demás": True,
    "Que tiene una naturaleza por lo cual puede perdonar": False,
    "Que generalmente es muy confiable": False,
    "Que puede ser frío/a y distante": True,
    "Que es muy considerado/a y amable con los demás": False,
    "Que a veces puede tratar mal a los demás": True,
    "A quien le gusta cooperar con los demás": False,
}
BFI_CONSCIENTIOUSNESS = {
    "Que tiene capacidad para finalizar una tarea": False,
    "Que puede ser un poco descuidado/a": True,
    "Que es un trabajador/a confiable": False,
    "Que tiende a ser desorganizado/a": True,
    "Que tiende a ser perezoso/a": True,
    "Que persevera hasta que las tareas estén terminadas": False,
    "Que hace las cosas de modo eficiente": False,
    "Que puede fijarse metas y seguirlas": False,
    "Que se distrae fácilmente": True,
}
BFI_NEUROTICISM = {
    "Que es depresivo/a o triste": False,
    "Que es relajado/a y que maneja bien los problemas": True,
    "Que puede ser tenso/a": False,
    "Que se preocupa mucho por todo": False,
    "Que es emocionalmente estable y que no se altera fácilmente": True,
    "Que puede tener alteraciones en los estados de ánimo": False,
    "Que permanece calmo/a en situaciones tensas": True,
    "Que se pone nervioso/a fácilmente": False,
}
BFI_OPENNESS = {
    "Que es original y a quien se le ocurren nuevas ideas": False,
    "Que es curioso/a respecto de las cosas": False,
    "Que es ingenioso/a": False,
    "Que tiene una imaginación muy activa": False,
    "Que es imaginativo/a": False,
    "Que tiene valores artísticos": False,
    "Que prefiere el trabajo rutinario": True,
    "A quien le gusta pensar y reflexionar": False,
    "Que tiene gustos sofisticados en arte": False,
    "Que tiene pocos intereses artísticos": True,
}

# STAI-R — item text fragments; True = reverse-scored (max=4)
STAI_R_ITEMS = {
    "Me siento bien": True,
    "Me siento nervioso": False,
    "\u201ca gusto\u201d conmigo mismo": True,
    "Quisiera ser tan feliz como otros": False,
    "Siento que fallo": False,
    "Me siento descansado": True,
    "Soy una persona tranquila, serena y calmada": True,
    "Siento que las dificultades se amontonan": False,
    "Me preocupo demasiado por cosas sin importancia": False,
    "Soy feliz": True,
    "Tengo malos pensamientos": False,
    "Me falta confianza en mí mismo": False,
    "Me siento seguro": True,
    "Puedo decidirme rápidamente": True,
    "fuera de lugar": False,
    "Me siento satisfecho": True,
    "Algunas cosas poco importantes ocupan mi cabeza": False,
    "Los desengaños me afectan tanto": False,
    "Soy una persona estable": True,
    "Cuando pienso en las cosas que tengo entre manos": False,
}

# TAS — 34 binary items (Sí=1, No=0). Matched by unique fragments.
TAS_ITEMS = [
    "veces me siento y vivo las cosas como cuando era niño",
    "Puede conmoverme mucho el lenguaje poético",
    "llego a implicar tanto al ver una película",
    "miro fijamente una imagen y después retiro",
    "veces siento como si mi mente pudiera abarcar",
    "Me gusta observar cómo las nubes cambian de forma",
    "lo deseo puedo imaginar o soñar despierto con algunas cosas",
    "realmente sé a qué se refieren las personas que hablan",
    "En ocasiones dejo de ser yo mismo y experimento",
    "Los materiales como la lana, la arena",
    "veces experimento las cosas como si fueran doblemente reales",
    "Cuando escucho música, puedo quedarme tan absorto",
    "lo deseo puedo imaginar que mi cuerpo",
    "A menudo puedo percibir de algún modo la presencia de otra persona",
    "crepitar de las llamas de una chimenea",
    "veces es posible para mí estar completamente enfrascado",
    "Los colores tienen significados especiales",
    "Puedo ensimismarme mientras realizo una tarea rutinaria",
    "recordar ciertas experiencias de mi pasado con tanta claridad",
    "Cosas que para otros parecen no tener sentido",
    "Si actuara en una representación",
    "Mis pensamientos a menudo no me vienen en palabras sino en imágenes",
    "Suelo disfrutar con pequeñas cosas",
    "Cuando escucho música de órgano",
    "veces puedo convertir el ruido en música",
    "Ciertos perfumes y aromas evocan",
    "Algunas melodías me recuerdan imágenes",
    "A menudo sé lo que alguien va a decir antes",
    "Con frecuencia tengo",                             # "recuerdos físicos" uses curly quotes; unique prefix
    "El sonido de una voz puede ser tan fascinante para mí que podría",
    "veces, de algún modo siento la presencia",
    "veces, me vienen pensamientos e imágenes",
    "Encuentro que los olores tienen diferentes",
    "puesta de sol puede conmoverme enormemente",
]

# MWQ — 5 items (mean, 1–6)
MWQ_ITEMS = [
    "Me resulta difícil mantener la concentración en trabajos sencillos",
    "Mientras leo, me doy cuenta de que no he estado pensando",
    "Hago las cosas sin prestar total atención",
    "Me encuentro escuchando a medias al mismo tiempo",
    "Me distraigo durante conferencias y presentaciones",
]

# SRIS — SR (Self-Reflection) and IN (Insight) items; True = reverse-scored (max=6)
SRIS_SR_ITEMS = {
    "No pienso habitualmente en mis pensamientos": True,
    "No estoy realmente interesado en analizar mi comportamiento": True,
    "Es importante para mí evaluar las cosas que hago": False,
    "Estoy muy interesado en examinar lo que pienso": False,
    "Rara vez dedico tiempo a la autorreflexión": True,
    "A menudo pienso en lo que siento": False,
    "Por lo general tengo una idea muy clara de por qué me he comportado": False,
    "Es importante para mí tratar de entender lo que significan mis sentimientos": False,
    "Realmente no pienso en por qué me comporto de la forma": True,
    "Tengo una clara necesidad de comprender la forma en que funciona": False,
    "Con frecuencia me tomo un tiempo para reflexionar sobre mis pensamientos": False,
    "Es importante para mí poder entender cómo surgen mis pensamientos": False,
}
SRIS_IN_ITEMS = {
    "Normalmente soy consciente de mis pensamientos": False,
    "A menudo me confunde la forma en que me siento acerca de las cosas": True,
    "A menudo soy consciente de que tengo un sentimiento, pero a menudo no sé": True,
    "Examino mis sentimientos con frecuencia": False,
    "Mi comportamiento a menudo me desconcierta": True,
    "Pensar en mis pensamientos me confunde más": True,
    "A menudo me resulta difícil dar sentido a lo que siento": True,
    "Suelo saber por qué me siento de determinada manera": False,
}

# ADHD-RS — items in each subscale
ADHD_INATTENTION = [
    "Al hacer mi trabajo no logro fijar mi atención",
    "Tengo dificultad para sostener mi atención",
    "No presto atención cuando se me habla directamente",
    "No sigo instrucciones de principio a fin",
    "Tengo dificultad para organizar las tareas",
    "Me disgusta, evito o estoy reticente a llevar a cabo trabajo",
    "Pierdo cosas que son necesarias para llevar a cabo tareas",
    "Me distraigo fácilmente",
    "Soy olvidadizo en las actividades diarias",
]
ADHD_HYPERACTIVITY = [
    "Meneo las manos o los pies o me muevo constantemente",
    "Me levanto del asiento en situaciones en donde se espera",
    "Me siento inquieto",
    "Tengo dificultades para llevar a cabo actividades en mi tiempo libre",
    "Me siento como si tuviese que «moverme continuamente»",
    "Hablo en exceso",
    "Contesto abruptamente antes de que otros terminen",
    "Tengo dificultad para esperar mi turno",
    "Interrumpo a los demás o soy entrometido",
]

# SSS — 22 items (total) + 4 subscales (by 0-based item index)
SSS_ITEMS = [
    "La opinión de los demás cuenta mucho para mí",           # 0  influenciabilidad
    "Puedo imaginar cosas de forma clara y nítida",           # 1  fantaseo
    "Me dejo llevar por los demás",                           # 2  influenciabilidad
    "Es fácil para mí contagiarme del estado de ánimo",       # 3  influenciabilidad
    "Soy una persona sugestionable",                          # 4  influenciabilidad
    "Tengo ideas o pensamientos supersticiosos",              # 5  influenciabilidad
    "Me suelen afectar las películas de terror",              # 6  emocional
    "Cuando me concentro en algo, puedo quedarme absorto",    # 7  absorcion
    "Soy una persona impresionable",                          # 8  absorcion
    "Cuando me concentro en mis pensamientos, pierdo",        # 9  absorcion
    "Cuando escucho la música que me gusta, me dejo llevar",  # 10 absorcion
    "El sonido de una voz puede ser tan fascinante para mí",  # 11 influenciabilidad
    "Tengo facilidad para concentrarme en la tarea",          # 12 absorcion
    "Mientras veo una película, un programa de TV",           # 13 fantaseo
    "Puedo recordar ciertas experiencias pasadas de mi vida", # 14 fantaseo
    "Fantaseo acerca de las cosas que me ocurren",            # 15 fantaseo
    "Sueño despierto/a",                                      # 16 fantaseo
    "Las películas emotivas me hacen llorar fácilmente",      # 17 emocional
    "Cambio de opinión con facilidad",                        # 18 influenciabilidad
    "Tiendo a creer lo que me dicen los demás",               # 19 influenciabilidad
    "Hay personas que me fascinan al primer golpe de vista",  # 20 influenciabilidad
    "Dejo que determinadas personas influyan en mí",          # 21 influenciabilidad
]
SSS_SUBSCALE_INDICES = {
    "SSS_daydreaming": [1, 13, 14, 15, 16],
    "SSS_absorption": [7, 8, 9, 10, 12],
    "SSS_emotional": [6, 17],
    "SSS_suggestibility": [0, 2, 3, 4, 5, 11, 18, 19, 20, 21],
}

# RCTQ — 34 items; subscale membership by 0-based item index
RCTQ_ITEMS = [
    "Tengo demasiados pensamientos al mismo tiempo",           # 0  crowded
    "Mis pensamientos corren a 200km/h",                       # 1  racing
    "Mis pensamientos se enredan y se mezclan",                # 2  crowded
    "Los pensamientos se acumulan en mi cabeza",               # 3  crowded
    "Mis pensamientos cambian de tema constantemente",         # 4  racing
    "Cuando hablo, siento menos angustia por el flujo",        # 5  overactivation
    "Mis pensamientos despegan por sí solos",                  # 6  racing
    "Hay una sucesión de pensamientos en mi mente",            # 7  crowded
    "Muchos pensamientos surgen y cruzan mi mente",            # 8  crowded
    "La intensidad de mi actividad mental es insoportable",    # 9  crowded
    "Mi mente 'salta' de un pensamiento a otro sin cesar",     # 10 racing
    "Cada objeto, cada detalle a mi alrededor da lugar",       # 11 crowded
    "Mi cerebro no puede manejar todos estos pensamientos",    # 12 racing
    "Me siento angustiado en mi vida diaria por la gran",      # 13 crowded
    "No puedo detener el mecanismo que genera",                # 14 crowded
    "En cualquier momento, una gran cantidad de pensamientos", # 15 racing
    "Mis pensamientos corren cuando mi atención no está",      # 16 crowded
    "Mis pensamientos desbordan: es como una sobrecarga",      # 17 overactivation
    "Mi cerebro se mueve más rápido que mi cuerpo",            # 18 crowded
    "En cualquier momento, nuevos pensamientos brotan",        # 19 racing
    "Todo lo que escucho o veo da lugar inmediatamente",       # 20 overactivation
    "No hay suficiente tiempo para comprender el significado", # 21 crowded
    "Mantenerse enfocado en medio de esta sobrecarga",         # 22 crowded
    "Los pensamientos se amontonan en mi cabeza",              # 23 crowded
    "Un pensamiento lleva inmediatamente a otro",              # 24 racing
    "Mis pensamientos vuelan en todas direcciones",            # 25 overactivation
    "Me resulta difícil expresarme debido a la cantidad",      # 26 racing
    "Mis pensamientos corren demasiado rápido",                # 27 racing
    "Mi hiperactividad mental es agotadora",                   # 28 crowded
    "No puedo reducir o disminuir el flujo de pensamientos",   # 29 racing
    "Mis pensamientos a menudo me alejan mucho de mi idea",    # 30 overactivation
    "Cuando mis pensamientos corren, me desconecto",           # 31 crowded
    "Mis pensamientos chocan entre sí en mi cabeza",           # 32 crowded
    "Hay un desfile permanente de pensamientos en mi mente",   # 33 crowded
]
RCTQ_SUBSCALE_INDICES = {
    "RCTQ_racing": [1, 4, 6, 10, 12, 15, 19, 24, 26, 27, 29],
    "RCTQ_crowded": [0, 2, 3, 7, 8, 9, 11, 13, 14, 16, 18, 21, 22, 23, 28, 31, 32, 33],
    "RCTQ_overactivation": [5, 17, 20, 25, 30],
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def load_surveymonkey_data(
    filepath: str,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Load a SurveyMonkey double-header CSV.

    Parameters
    ----------
    filepath : str
        Path to the raw SurveyMonkey CSV.

    Returns
    -------
    questions : pd.Series
        Row 0 — question text (NaN for sub-columns within a question group).
    options : pd.Series
        Row 1 — option/column labels (full option text for each column).
    data : pd.DataFrame
        Participant responses starting from row 2, string dtype.
    """
    df_raw = pd.read_csv(filepath, header=None, dtype=str)
    questions = df_raw.iloc[0]
    options = df_raw.iloc[1]
    data = df_raw.iloc[2:].reset_index(drop=True)
    return questions, options, data


def find_item_cols(
    options: pd.Series,
    item_fragment: str,
    col_start: int = 0,
    col_end: int | None = None,
) -> list[int]:
    """Find column indices whose option text contains a given item fragment.

    Parameters
    ----------
    options : pd.Series
        Options row (row 1) from the SurveyMonkey export.
    item_fragment : str
        Text fragment to search within each option string.
    col_start : int
        First column to consider (inclusive).
    col_end : int, optional
        One past the last column to consider. Defaults to len(options).

    Returns
    -------
    list[int]
        Sorted list of matching column indices.
    """
    end = col_end if col_end is not None else len(options)
    return [i for i in range(col_start, end) if item_fragment in str(options.iloc[i])]


def extract_selected_value(
    data: pd.DataFrame,
    col_indices: list[int],
) -> pd.Series:
    """Return the first non-NaN cell value from a one-hot column group.

    In SurveyMonkey exports each single-select item stores the selected
    option's label in the corresponding column; all other columns are NaN.

    Parameters
    ----------
    data : pd.DataFrame
        Participant data rows (string dtype).
    col_indices : list[int]
        Column indices belonging to a single item.

    Returns
    -------
    pd.Series
        Selected option text per participant (pd.NA when missing).
    """
    subset = data.iloc[:, col_indices]

    def _first_non_nan(row: pd.Series) -> str | float:
        vals = row.dropna()
        return vals.iloc[0] if len(vals) > 0 else pd.NA

    return subset.apply(_first_non_nan, axis=1)


def score_one_hot_item(
    data: pd.DataFrame,
    col_indices: list[int],
    option_map: dict,
    reverse: bool = False,
    max_score: int | None = None,
) -> pd.Series:
    """Score a single psychometric item from one-hot columns.

    Parameters
    ----------
    data : pd.DataFrame
        Participant data rows.
    col_indices : list[int]
        Columns for this item (one-hot format).
    option_map : dict
        Maps option label string → numeric score.
    reverse : bool
        If True apply reverse scoring: max_score + 1 − score.
    max_score : int, optional
        Required when reverse=True.

    Returns
    -------
    pd.Series
        Float scores; NaN when option not found in option_map.
    """
    assert not reverse or max_score is not None, "max_score required for reverse scoring"
    selected = extract_selected_value(data, col_indices)
    scores = selected.map(option_map).astype(float)
    if reverse:
        scores = max_score + 1 - scores
    return scores


def extract_flag(data: pd.DataFrame, col_idx: int) -> pd.Series:
    """Return binary (0/1) flag: 1 when the column is not NaN.

    Parameters
    ----------
    data : pd.DataFrame
        Participant data rows.
    col_idx : int
        Column index to check.

    Returns
    -------
    pd.Series
        Integer 0/1 per participant.
    """
    return data.iloc[:, col_idx].notna().astype(int)


def extract_open_text(data: pd.DataFrame, col_idx: int) -> pd.Series:
    """Return raw text from an open-ended (text-input) column.

    Parameters
    ----------
    data : pd.DataFrame
        Participant data rows.
    col_idx : int
        Column index of the text-input field.

    Returns
    -------
    pd.Series
        String values; NaN when blank.
    """
    return data.iloc[:, col_idx]


# =============================================================================
# DEMOGRAPHIC & CLINICAL SCORING
# =============================================================================


def score_demographics(
    data: pd.DataFrame, options: pd.Series
) -> pd.DataFrame:
    """Extract and code demographic variables.

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row from the SurveyMonkey export.

    Returns
    -------
    pd.DataFrame
        Columns: subject_id, age, gender, education_level (ordinal 1–6),
        career, residence.
    """
    out = pd.DataFrame(index=data.index)

    out["subject_id"] = data.iloc[:, 9]
    out["age"] = pd.to_numeric(data.iloc[:, 10], errors="coerce")

    # Gender — one-hot cols 11–14
    gender_cols = find_item_cols(options, "Género", 11, 15) + find_item_cols(
        options, "Masculino", 11, 15
    ) + find_item_cols(options, "Femenino", 11, 15)
    # Simpler: just extract the first non-NaN from cols 11–14
    gender_raw = extract_selected_value(data, list(range(11, 15)))
    out["gender"] = gender_raw.str.strip()

    out["education_level"] = (
        extract_selected_value(data, list(range(15, 21)))
        .map(EDUCATION_ORDINAL)
        .astype(float)
    )
    out["education_label"] = extract_selected_value(data, list(range(15, 21)))

    out["career"] = data.iloc[:, 21]
    out["residence"] = extract_selected_value(data, list(range(22, 24))).str.strip()

    return out


def score_clinical_history(
    data: pd.DataFrame, options: pd.Series
) -> pd.DataFrame:
    """Extract clinical history variables as binary flags.

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Binary flags for treatment types, current/previous diagnoses,
        and professional diagnoses. Text captured for 'Otro' fields.
    """
    out = pd.DataFrame(index=data.index)

    # Current treatment (cols 24–28)
    out["treatment_psychological"] = extract_flag(data, 25)
    out["treatment_psychiatric"] = extract_flag(data, 26)
    out["treatment_medical"] = extract_flag(data, 27)
    out["treatment_other"] = extract_open_text(data, 28)

    # Current medical diagnoses (cols 29–33)
    out["diag_current_pregnant"] = extract_flag(data, 30)
    out["diag_current_cardiac"] = extract_flag(data, 31)
    out["diag_current_neurological"] = extract_flag(data, 32)
    out["diag_current_other"] = extract_open_text(data, 33)

    # Previous medical diagnoses (cols 34–37)
    out["diag_prev_cardiac"] = extract_flag(data, 35)
    out["diag_prev_neurological"] = extract_flag(data, 36)
    out["diag_prev_other"] = extract_open_text(data, 37)

    # Professional psychiatric/psychological diagnoses (cols 38–45)
    out["diag_prof_anxiety"] = extract_flag(data, 39)
    out["diag_prof_depression"] = extract_flag(data, 40)
    out["diag_prof_bipolar"] = extract_flag(data, 41)
    out["diag_prof_schizophrenia"] = extract_flag(data, 42)
    out["diag_prof_eating_disorder"] = extract_flag(data, 43)
    out["diag_prof_personality_disorder"] = extract_flag(data, 44)
    out["diag_prof_other"] = extract_open_text(data, 45)

    return out


def score_substance_use(
    data: pd.DataFrame, options: pd.Series
) -> pd.DataFrame:
    """Extract and code substance use history variables.

    Frequency questions → ordinal integer (0 = never, higher = more frequent).
    Multi-select substances → binary (0/1) flags.
    'Otro (especifique)' fields → text columns.

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Caffeine, alcohol, cannabis frequencies; other substance flags;
        cognitive enhancer flags.
    """
    out = pd.DataFrame(index=data.index)

    # Caffeine frequency (cols 46–54)
    caffeine_freq_cols = list(range(46, 54))  # exclude Otro col 54
    out["caffeine_freq"] = (
        extract_selected_value(data, caffeine_freq_cols)
        .map(SUBSTANCE_FREQ_REGULAR)
        .astype(float)
    )
    out["caffeine_freq_other"] = extract_open_text(data, 54)

    # Alcohol frequency (cols 55–63)
    alcohol_freq_cols = list(range(55, 63))
    out["alcohol_freq"] = (
        extract_selected_value(data, alcohol_freq_cols)
        .map(SUBSTANCE_FREQ_REGULAR)
        .astype(float)
    )
    out["alcohol_freq_other"] = extract_open_text(data, 63)

    # Cannabis frequency (cols 64–72)
    cannabis_freq_cols = list(range(64, 72))
    out["cannabis_freq"] = (
        extract_selected_value(data, cannabis_freq_cols)
        .map(SUBSTANCE_FREQ_REGULAR)
        .astype(float)
    )
    out["cannabis_freq_other"] = extract_open_text(data, 72)

    # Other psychoactive substances — binary flags (cols 73–81)
    out["substance_cocaine"] = extract_flag(data, 74)
    out["substance_ecstasy"] = extract_flag(data, 75)
    out["substance_lsd"] = extract_flag(data, 76)
    out["substance_mushrooms"] = extract_flag(data, 77)
    out["substance_amphetamines"] = extract_flag(data, 78)
    out["substance_heroin"] = extract_flag(data, 79)
    out["substance_ketamine"] = extract_flag(data, 80)
    out["substance_other"] = extract_open_text(data, 81)

    # Frequency of other substances (cols 82–90)
    other_freq_cols = list(range(82, 90))
    out["substance_other_freq"] = (
        extract_selected_value(data, other_freq_cols)
        .map(SUBSTANCE_FREQ_OTHER)
        .astype(float)
    )

    # Cognitive enhancers — binary flags (cols 91–95)
    out["ce_ritalin"] = extract_flag(data, 92)
    out["ce_modafinil"] = extract_flag(data, 93)
    out["ce_adderall"] = extract_flag(data, 94)
    out["ce_other"] = extract_open_text(data, 95)

    # Frequency of cognitive enhancers (cols 96–104)
    ce_freq_cols = list(range(96, 104))
    out["ce_freq"] = (
        extract_selected_value(data, ce_freq_cols)
        .map(SUBSTANCE_FREQ_OTHER)
        .astype(float)
    )

    return out


# =============================================================================
# SCALE SCORING FUNCTIONS
# =============================================================================


def score_bfi(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Big Five Inventory (BFI).

    Each subscale is the mean of its items after reverse-scoring.
    Scale range per item: 1–5.

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Columns: BFI_extraversion, BFI_agreeableness, BFI_conscientiousness,
        BFI_neuroticism, BFI_openness (means, 1–5).
    """
    c_start, c_end = COL_RANGES["bfi"]

    def _score_subscale(
        item_dict: dict[str, bool],
    ) -> pd.Series:
        item_scores = []
        for item_fragment, is_reversed in item_dict.items():
            cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
            assert len(cols) > 0, f"BFI item not found: {item_fragment!r}"
            s = score_one_hot_item(
                data, cols, LIKERT_5_BFI, reverse=is_reversed, max_score=5
            )
            item_scores.append(s)
        return pd.concat(item_scores, axis=1).mean(axis=1)

    out = pd.DataFrame(index=data.index)
    out["BFI_extraversion"] = _score_subscale(BFI_EXTRAVERSION)
    out["BFI_agreeableness"] = _score_subscale(BFI_AGREEABLENESS)
    out["BFI_conscientiousness"] = _score_subscale(BFI_CONSCIENTIOUSNESS)
    out["BFI_neuroticism"] = _score_subscale(BFI_NEUROTICISM)
    out["BFI_openness"] = _score_subscale(BFI_OPENNESS)
    return out


def score_bdi(data: pd.DataFrame, questions: pd.Series) -> pd.DataFrame:
    """Score the Beck Depression Inventory II (BDI-II).

    Each item is answered by selecting one option whose text begins with the
    score (0, 1, 2, or 3). Items with a/b variants (sleep, appetite) use the
    leading digit. Total score is the sum of all 21 items (range 0–63).

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    questions : pd.Series
        Question names row (row 0) — used to locate BDI item anchors.

    Returns
    -------
    pd.DataFrame
        Column: BDI_total (0–63).
    """
    c_start, c_end = COL_RANGES["bdi"]

    # BDI item names appear in row 0 at the anchor column of each item
    bdi_item_names = [
        "Tristeza",
        "Pesimismo",
        "Fracaso",
        "Pérdida de Placer",
        "Sentimientos de Culpa",
        "Sentimientos de Castigo",
        "Disconformidad con Uno Mismo",
        "Autocrítica",
        "Pensamientos o Deseos Suicidas",
        "Llanto",
        "Agitación",
        "Pérdida de Interés",
        "Indecisión",
        "Desvalorización",
        "Pérdida de Energía",
        "Cambios en los Hábitos de Sueño",
        "Irritabilidad",
        "Cambios en el Apetito",
        "Dificultad de Concentración",
        "Cansancio o Fatiga",
        "Pérdida de Interés en el Sexo",
    ]

    # Build anchor column indices from row 0 within BDI range
    anchor_cols = [
        i
        for i in range(c_start, c_end + 1)
        if str(questions.iloc[i]) in bdi_item_names
    ]
    assert len(anchor_cols) == 21, (
        f"Expected 21 BDI anchors, found {len(anchor_cols)}"
    )

    # For each item, columns span from this anchor to just before the next
    anchor_cols_extended = anchor_cols + [c_end + 1]

    item_scores = []
    for i, anchor in enumerate(anchor_cols):
        item_cols = list(range(anchor, anchor_cols_extended[i + 1]))
        selected = extract_selected_value(data, item_cols)
        # Score = first character of the selected option text (0, 1, 2, or 3)
        scores = pd.to_numeric(
            selected.apply(
                lambda v: str(v)[0] if pd.notna(v) and str(v)[0].isdigit() else None
            ),
            errors="coerce",
        )
        item_scores.append(scores)

    out = pd.DataFrame(index=data.index)
    out["BDI_total"] = pd.concat(item_scores, axis=1).sum(axis=1, min_count=1)
    return out


def score_stai_r(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the STAI – Trait subscale (STAI-R).

    Items use a 4-point frequency scale; 9 items are reverse-scored.
    Total is the sum of all 20 items (range 20–80).

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Column: STAI_R (20–80).
    """
    c_start, c_end = COL_RANGES["stai_r"]
    item_scores = []
    for item_fragment, is_reversed in STAI_R_ITEMS.items():
        cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
        assert len(cols) > 0, f"STAI-R item not found: {item_fragment!r}"
        s = score_one_hot_item(
            data, cols, FREQ_4_STAI, reverse=is_reversed, max_score=4
        )
        item_scores.append(s)

    out = pd.DataFrame(index=data.index)
    out["STAI_R"] = pd.concat(item_scores, axis=1).sum(axis=1, min_count=1)
    return out


def score_tas(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Tellegen Absorption Scale (TAS).

    Each item is binary (Sí = 1, No = 0). Total is the sum (range 0–34).

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Column: TAS_total (0–34).
    """
    c_start, c_end = COL_RANGES["tas"]
    # Map: the cell value in the 'Sí' column is "Si"; in the 'No' column is "No"
    tas_map = {"Si": 1, "No": 0}
    item_scores = []
    for item_fragment in TAS_ITEMS:
        cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
        assert len(cols) > 0, f"TAS item not found: {item_fragment!r}"
        s = score_one_hot_item(data, cols, tas_map)
        item_scores.append(s)

    out = pd.DataFrame(index=data.index)
    out["TAS_total"] = pd.concat(item_scores, axis=1).sum(axis=1, min_count=1)
    return out


def score_mwq(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Mind-Wandering Questionnaire (MWQ).

    Five items on a 6-point frequency scale (endpoints labelled, middle points
    numeric). Score is the mean of all items (range 1–6).

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Column: MWQ_mean (1–6).
    """
    c_start, c_end = COL_RANGES["mwq"]
    item_scores = []
    for item_fragment in MWQ_ITEMS:
        cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
        assert len(cols) > 0, f"MWQ item not found: {item_fragment!r}"
        s = score_one_hot_item(data, cols, MWQ_6)
        item_scores.append(s)

    out = pd.DataFrame(index=data.index)
    out["MWQ_mean"] = pd.concat(item_scores, axis=1).mean(axis=1)
    return out


def score_sris(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Self-Reflection and Insight Scale (SRIS).

    Two subscales: Self-Reflection (SR, 12 items) and Insight (IN, 8 items).
    Items use a 6-point agreement scale; reversed items are noted.
    Scores are means per subscale (range 1–6).

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Columns: SRIS_reflection, SRIS_insight (1–6).
    """
    c_start, c_end = COL_RANGES["sris"]

    def _score_subscale(item_dict: dict[str, bool]) -> pd.Series:
        item_scores = []
        for item_fragment, is_reversed in item_dict.items():
            cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
            assert len(cols) > 0, f"SRIS item not found: {item_fragment!r}"
            s = score_one_hot_item(
                data, cols, LIKERT_6_SRIS, reverse=is_reversed, max_score=6
            )
            item_scores.append(s)
        return pd.concat(item_scores, axis=1).mean(axis=1)

    out = pd.DataFrame(index=data.index)
    out["SRIS_reflection"] = _score_subscale(SRIS_SR_ITEMS)
    out["SRIS_insight"] = _score_subscale(SRIS_IN_ITEMS)
    return out


def score_adhd(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Adult ADHD Rating Scale IV (ADHD-RS).

    Two subscales of 9 items each on a 4-point frequency scale (0–3).
    Total is the sum of both subscales (range 0–54 per subscale, 0–54 total).

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Columns: ADHD_inattention, ADHD_hyperactivity, ADHD_total (sums).
    """
    c_start, c_end = COL_RANGES["adhd"]

    def _score_subscale(item_list: list[str]) -> pd.Series:
        item_scores = []
        for item_fragment in item_list:
            cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
            assert len(cols) > 0, f"ADHD item not found: {item_fragment!r}"
            s = score_one_hot_item(data, cols, FREQ_4_ADHD)
            item_scores.append(s)
        return pd.concat(item_scores, axis=1).sum(axis=1, min_count=1)

    out = pd.DataFrame(index=data.index)
    out["ADHD_inattention"] = _score_subscale(ADHD_INATTENTION)
    out["ADHD_hyperactivity"] = _score_subscale(ADHD_HYPERACTIVITY)
    out["ADHD_total"] = out["ADHD_inattention"] + out["ADHD_hyperactivity"]
    return out


def score_sss(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Sensory Suggestibility Scale (SSS).

    22 items on a 5-point frequency scale. Total is the sum of all items.
    Four subscales scored by summing the designated items.

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Columns: SSS_total, SSS_daydreaming, SSS_absorption,
        SSS_emotional, SSS_suggestibility.
    """
    c_start, c_end = COL_RANGES["sss"]
    all_item_scores = []
    for item_fragment in SSS_ITEMS:
        cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
        assert len(cols) > 0, f"SSS item not found: {item_fragment!r}"
        s = score_one_hot_item(data, cols, FREQ_5_SSS)
        all_item_scores.append(s)

    item_matrix = pd.concat(all_item_scores, axis=1)
    item_matrix.columns = range(len(SSS_ITEMS))

    out = pd.DataFrame(index=data.index)
    out["SSS_total"] = item_matrix.sum(axis=1, min_count=1)
    for subscale_name, indices in SSS_SUBSCALE_INDICES.items():
        out[subscale_name] = item_matrix.iloc[:, indices].sum(axis=1, min_count=1)
    return out


def score_rctq(data: pd.DataFrame, options: pd.Series) -> pd.DataFrame:
    """Score the Racing and Crowded Thoughts Questionnaire (RCTQ).

    34 items on a 5-point agreement scale. Total and three subscales.

    Parameters
    ----------
    data : pd.DataFrame
        Raw participant data.
    options : pd.Series
        Option labels row.

    Returns
    -------
    pd.DataFrame
        Columns: RCTQ_total, RCTQ_racing, RCTQ_crowded, RCTQ_overactivation.
    """
    c_start, c_end = COL_RANGES["rctq"]
    all_item_scores = []
    for item_fragment in RCTQ_ITEMS:
        cols = find_item_cols(options, item_fragment, c_start, c_end + 1)
        assert len(cols) > 0, f"RCTQ item not found: {item_fragment!r}"
        s = score_one_hot_item(data, cols, LIKERT_5_RCTQ)
        all_item_scores.append(s)

    item_matrix = pd.concat(all_item_scores, axis=1)
    item_matrix.columns = range(len(RCTQ_ITEMS))

    out = pd.DataFrame(index=data.index)
    out["RCTQ_total"] = item_matrix.sum(axis=1, min_count=1)
    for subscale_name, indices in RCTQ_SUBSCALE_INDICES.items():
        out[subscale_name] = item_matrix.iloc[:, indices].sum(axis=1, min_count=1)
    return out


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    """Load raw data, score all scales, and save the output CSV."""
    print(f"Loading: {INPUT_FILE}")
    questions, options, data = load_surveymonkey_data(INPUT_FILE)
    print(f"  {len(data)} participants, {data.shape[1]} columns")

    print("Scoring demographics and clinical history...")
    df_demo = score_demographics(data, options)
    df_clinical = score_clinical_history(data, options)
    df_substance = score_substance_use(data, options)

    print("Scoring BFI...")
    df_bfi = score_bfi(data, options)

    print("Scoring BDI...")
    df_bdi = score_bdi(data, questions)

    print("Scoring STAI-R...")
    df_stai = score_stai_r(data, options)

    print("Scoring TAS...")
    df_tas = score_tas(data, options)

    print("Scoring MWQ...")
    df_mwq = score_mwq(data, options)

    print("Scoring SRIS...")
    df_sris = score_sris(data, options)

    print("Scoring ADHD-RS...")
    df_adhd = score_adhd(data, options)

    print("Scoring SSS...")
    df_sss = score_sss(data, options)

    print("Scoring RCTQ...")
    df_rctq = score_rctq(data, options)

    result = pd.concat(
        [
            df_demo,
            df_clinical,
            df_substance,
            df_bfi,
            df_bdi,
            df_stai,
            df_tas,
            df_mwq,
            df_sris,
            df_adhd,
            df_sss,
            df_rctq,
        ],
        axis=1,
    )

    # Sanity checks on plausible value ranges
    checks = {
        "BDI_total": (0, 63),
        "STAI_R": (20, 80),
        "TAS_total": (0, 34),
        "MWQ_mean": (1, 6),
        "SRIS_reflection": (1, 6),
        "SRIS_insight": (1, 6),
        "ADHD_inattention": (0, 27),
        "ADHD_hyperactivity": (0, 27),
    }
    print("\nRange checks:")
    for col, (lo, hi) in checks.items():
        col_data = result[col].dropna()
        ok = col_data.between(lo, hi).all()
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] {col}: min={col_data.min():.1f}, max={col_data.max():.1f} (expected {lo}–{hi})")

    result.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"  {len(result)} rows × {result.shape[1]} columns")


if __name__ == "__main__":
    main()
