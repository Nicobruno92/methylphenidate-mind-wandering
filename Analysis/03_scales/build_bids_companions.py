"""
Build BIDS-compatible companion files for results/metadata.csv.

Generates three files:
  - results/metadata.json      : BIDS data dictionary (sidecar) for metadata.csv.
                                 Documents all 114 columns with LongName, Description,
                                 Units, Levels (categorical), and Source.
  - results/participants.tsv   : BIDS participants table (one row per subject).
                                 Contains only subject-level constants (demographics,
                                 baseline psychometrics, study logistics).
  - results/participants.json  : BIDS data dictionary for participants.tsv.

BIDS references
---------------
https://bids-specification.readthedocs.io/en/stable/03-modality-agnostic-files.html
https://bids-specification.readthedocs.io/en/stable/appendices/schema.html

Usage
-----
conda run -n eeg python Analysis/03_scales/build_bids_companions.py
"""

# === Imports ===
import json
import os
import git
import pandas as pd

# === Configuration ===
project_root = git.Repo(".", search_parent_directories=True).working_tree_dir

METADATA_FILE   = os.path.join(project_root, "results", "metadata.csv")
OUT_METADATA_DD = os.path.join(project_root, "results", "metadata.json")
OUT_PARTS_TSV   = os.path.join(project_root, "results", "participants.tsv")
OUT_PARTS_DD    = os.path.join(project_root, "results", "participants.json")

# Columns that are per-session (vary within subject across sessions A and B)
# These appear in metadata.csv but NOT in participants.tsv
SESSION_LEVEL_COLS = [
    "STAI_E", "PANAS_PA", "PANAS_NA", "PSS_total", "GSQS_15",
    "IMI_enjoyment", "IMI_value", "IMI_choice",
    "DEQ_feel", "DEQ_high", "DEQ_dislike", "DEQ_like", "DEQ_more",
    "date", "sleep_hours", "eeg_ok", "exg5_ok", "pre_scales_ok",
    "dose_time", "sart1_time", "resting_time", "narrative_time",
    "sart2_time", "post_scales_time",
    "delta_min_dose_to_sart1", "delta_min_dose_to_resting",
    "delta_min_dose_to_narrative", "delta_min_dose_to_sart2",
    "delta_min_dose_to_post_scales",
    "obs", "treatment", "belief",
]

# =============================================================================
# VARIABLE DEFINITIONS — BIDS data dictionaries
# =============================================================================

# Shared level definitions
BINARY_LEVELS = {"0": "No", "1": "Yes"}

SUBSTANCE_FREQ_LEVELS = {
    "0": "Never",
    "1": "Once a month",
    "2": "Once every two weeks",
    "3": "1–2 times a week",
    "4": "3–4 times a week",
    "5": "5–6 times a week",
    "6": "Once a day",
    "7": "More than once a day",
}

SUBSTANCE_FREQ_OTHER_LEVELS = {
    "1": "Once a year",
    "2": "Once every 6 months",
    "3": "Once every 2 months",
    "4": "Once a month",
    "5": "Once every two weeks",
    "6": "Once a week",
    "7": "More than once a week",
    "8": "Once a day",
}

EDUCATION_LEVELS = {
    "1": "Complete primary",
    "2": "Complete secondary",
    "3": "Incomplete university/tertiary",
    "4": "Complete university/tertiary",
    "5": "Incomplete postgraduate/doctorate",
    "6": "Complete postgraduate/doctorate",
}

TREATMENT_LEVELS = {"methylphenidate": "Methylphenidate (active drug)", "placebo": "Placebo"}
BELIEF_LEVELS    = {"methylphenidate": "Believed they received methylphenidate", "placebo": "Believed they received placebo"}


def _dd(long: str, desc: str, **kwargs) -> dict:
    """Build a BIDS data-dictionary entry."""
    entry = {"LongName": long, "Description": desc}
    entry.update(kwargs)
    return entry


# ---------------------------------------------------------------------------
# Metadata data dictionary  (all 114 columns)
# ---------------------------------------------------------------------------

METADATA_DD: dict[str, dict] = {

    # --- Identifiers ---
    "subject_id": _dd(
        "Subject identifier",
        "Numeric identifier assigned to each participant. Corresponds to the BIDS sub-XX label (zero-padded to two digits).",
    ),
    "session": _dd(
        "Session label",
        "Experimental session identifier. Counterbalanced crossover: session A and session B differ in drug assignment.",
        Levels={"A": "Session A", "B": "Session B"},
    ),

    # --- Demographics ---
    "age": _dd("Age", "Age at time of enrollment.", Units="years"),
    "gender": _dd(
        "Gender identity",
        "Self-reported gender identity.",
        Levels={"Masculino": "Male", "Femenino": "Female", "No binarie": "Non-binary"},
    ),
    "education_level": _dd(
        "Education level (ordinal)",
        "Highest completed education level, encoded as an ordered integer.",
        Levels=EDUCATION_LEVELS,
    ),
    "education_label": _dd(
        "Education level (label)",
        "Highest completed education level as a text label (Spanish). See education_level for the ordinal encoding.",
    ),
    "career": _dd("Academic career", "Current or most recently completed field of study (open-ended text)."),
    "residence": _dd("Province of residence", "Argentine province of current residence (open-ended text)."),

    # --- Medical / treatment history ---
    "treatment_psychological": _dd(
        "Current psychological treatment",
        "Participant is currently receiving psychological or psychotherapeutic treatment.",
        Levels=BINARY_LEVELS,
    ),
    "treatment_psychiatric": _dd(
        "Current psychiatric treatment",
        "Participant is currently receiving psychiatric treatment or prescribed psychiatric medication.",
        Levels=BINARY_LEVELS,
    ),
    "treatment_medical": _dd(
        "Current medical treatment",
        "Participant is currently receiving any other medical treatment.",
        Levels=BINARY_LEVELS,
    ),
    "treatment_other": _dd(
        "Other current treatment (text)",
        "Free-text description of other current medical or psychological treatment.",
    ),
    "diag_current_pregnant": _dd(
        "Currently pregnant",
        "Participant reported current pregnancy (exclusion criterion).",
        Levels=BINARY_LEVELS,
    ),
    "diag_current_cardiac": _dd(
        "Current cardiac diagnosis",
        "Participant reported a current cardiac condition.",
        Levels=BINARY_LEVELS,
    ),
    "diag_current_neurological": _dd(
        "Current neurological diagnosis",
        "Participant reported a current neurological condition.",
        Levels=BINARY_LEVELS,
    ),
    "diag_current_other": _dd(
        "Other current diagnosis (text)",
        "Free-text description of other current medical diagnoses.",
    ),
    "diag_prev_cardiac": _dd(
        "Previous cardiac diagnosis",
        "Participant reported a prior cardiac condition.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prev_neurological": _dd(
        "Previous neurological diagnosis",
        "Participant reported a prior neurological condition.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prev_other": _dd(
        "Other previous diagnosis (text)",
        "Free-text description of other prior medical diagnoses.",
    ),
    "diag_prof_anxiety": _dd(
        "Professional anxiety diagnosis",
        "Participant has received a professional diagnosis of an anxiety disorder.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prof_depression": _dd(
        "Professional depression diagnosis",
        "Participant has received a professional diagnosis of a depressive disorder.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prof_bipolar": _dd(
        "Professional bipolar disorder diagnosis",
        "Participant has received a professional diagnosis of bipolar disorder.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prof_schizophrenia": _dd(
        "Professional schizophrenia diagnosis",
        "Participant has received a professional diagnosis of schizophrenia or psychotic disorder.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prof_eating_disorder": _dd(
        "Professional eating disorder diagnosis",
        "Participant has received a professional diagnosis of an eating disorder.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prof_personality_disorder": _dd(
        "Professional personality disorder diagnosis",
        "Participant has received a professional diagnosis of a personality disorder.",
        Levels=BINARY_LEVELS,
    ),
    "diag_prof_other": _dd(
        "Other professional diagnosis (text)",
        "Free-text description of other professional psychiatric or psychological diagnoses.",
    ),

    # --- Substance use ---
    "caffeine_freq": _dd(
        "Caffeine consumption frequency",
        "Self-reported frequency of caffeine (coffee, tea, mate, energy drinks) consumption. "
        "Ordinal scale from the Escala Basal; minimum observed is 2 because all participants consume caffeine.",
        Levels={k: v for k, v in SUBSTANCE_FREQ_LEVELS.items() if k != "0"},
        Source="Escala Basal",
    ),
    "caffeine_freq_other": _dd(
        "Caffeine: other frequency (text)",
        "Free-text caffeine frequency if 'other' was selected.",
    ),
    "alcohol_freq": _dd(
        "Alcohol consumption frequency",
        "Self-reported frequency of alcohol consumption.",
        Levels=SUBSTANCE_FREQ_LEVELS,
        Source="Escala Basal",
    ),
    "alcohol_freq_other": _dd(
        "Alcohol: other frequency (text)",
        "Numeric ordinal from the 'other' alcohol-frequency option.",
    ),
    "cannabis_freq": _dd(
        "Cannabis consumption frequency",
        "Self-reported frequency of cannabis consumption.",
        Levels=SUBSTANCE_FREQ_LEVELS,
        Source="Escala Basal",
    ),
    "cannabis_freq_other": _dd(
        "Cannabis: other frequency (text)",
        "Free-text cannabis frequency if 'other' was selected.",
    ),
    "substance_cocaine": _dd("Cocaine use", "Participant has used cocaine.", Levels=BINARY_LEVELS),
    "substance_ecstasy": _dd("Ecstasy/MDMA use", "Participant has used ecstasy/MDMA.", Levels=BINARY_LEVELS),
    "substance_lsd": _dd("LSD use", "Participant has used LSD.", Levels=BINARY_LEVELS),
    "substance_mushrooms": _dd("Psilocybin mushrooms use", "Participant has used psilocybin mushrooms.", Levels=BINARY_LEVELS),
    "substance_amphetamines": _dd("Amphetamines use", "Participant has used amphetamines (non-prescribed).", Levels=BINARY_LEVELS),
    "substance_heroin": _dd("Heroin use", "Participant has used heroin.", Levels=BINARY_LEVELS),
    "substance_ketamine": _dd("Ketamine use", "Participant has used ketamine.", Levels=BINARY_LEVELS),
    "substance_other": _dd("Other substance use", "Participant has used another illicit substance.", Levels=BINARY_LEVELS),
    "substance_other_freq": _dd(
        "Other substance frequency",
        "Self-reported frequency of other substance use.",
        Levels=SUBSTANCE_FREQ_OTHER_LEVELS,
    ),

    # --- Cognitive enhancers ---
    "ce_ritalin": _dd("Non-prescribed Ritalin use", "Participant has used methylphenidate (Ritalin) without a prescription.", Levels=BINARY_LEVELS),
    "ce_modafinil": _dd("Non-prescribed modafinil use", "Participant has used modafinil without a prescription.", Levels=BINARY_LEVELS),
    "ce_adderall": _dd("Non-prescribed Adderall use", "Participant has used amphetamine salts (Adderall) without a prescription.", Levels=BINARY_LEVELS),
    "ce_other": _dd("Other cognitive enhancer use", "Participant has used another non-prescribed cognitive enhancer.", Levels=BINARY_LEVELS),
    "ce_freq": _dd(
        "Cognitive enhancer frequency",
        "Self-reported frequency of non-prescribed cognitive enhancer use.",
        Levels=SUBSTANCE_FREQ_OTHER_LEVELS,
        Source="Escala Basal",
    ),

    # --- Baseline psychometrics ---
    "BFI_extraversion": _dd(
        "BFI Extraversion subscale",
        "Big Five Inventory (BFI) — Extraversion subscale. Mean of 8 items on a 1–5 Likert scale. "
        "Higher scores indicate greater extraversion.",
        Range=[1.0, 5.0],
        Source="BFI — Escala Basal",
    ),
    "BFI_agreeableness": _dd(
        "BFI Agreeableness subscale",
        "Big Five Inventory (BFI) — Agreeableness subscale. Mean of 9 items on a 1–5 Likert scale.",
        Range=[1.0, 5.0],
        Source="BFI — Escala Basal",
    ),
    "BFI_conscientiousness": _dd(
        "BFI Conscientiousness subscale",
        "Big Five Inventory (BFI) — Conscientiousness subscale. Mean of 9 items on a 1–5 Likert scale.",
        Range=[1.0, 5.0],
        Source="BFI — Escala Basal",
    ),
    "BFI_neuroticism": _dd(
        "BFI Neuroticism subscale",
        "Big Five Inventory (BFI) — Neuroticism subscale. Mean of 8 items on a 1–5 Likert scale.",
        Range=[1.0, 5.0],
        Source="BFI — Escala Basal",
    ),
    "BFI_openness": _dd(
        "BFI Openness subscale",
        "Big Five Inventory (BFI) — Openness to Experience subscale. Mean of 10 items on a 1–5 Likert scale.",
        Range=[1.0, 5.0],
        Source="BFI — Escala Basal",
    ),
    "BDI_total": _dd(
        "BDI-II total score",
        "Beck Depression Inventory-II (BDI-II). Sum of 21 items (0–3 each). "
        "0–13: minimal depression; 14–19: mild; 20–28: moderate; 29–63: severe.",
        Range=[0.0, 63.0],
        Source="BDI-II — Escala Basal",
    ),
    "STAI_R": _dd(
        "STAI trait anxiety score",
        "State-Trait Anxiety Inventory (STAI-R) — Trait subscale. "
        "Sum of 20 items (1–4 each); higher scores indicate greater trait anxiety.",
        Range=[20.0, 80.0],
        Source="STAI — Escala Basal",
    ),
    "TAS_total": _dd(
        "TAS-20 total score",
        "Toronto Alexithymia Scale (TAS-20). Sum of 20 items (1–5 each). "
        "≥61: alexithymia present; 52–60: possible alexithymia; ≤51: no alexithymia.",
        Range=[20.0, 100.0],
        Source="TAS-20 — Escala Basal",
    ),
    "MWQ_mean": _dd(
        "MWQ mean score",
        "Mind-Wandering Questionnaire (MWQ). Mean of 5 items on a 1–6 Likert scale. "
        "Higher scores indicate greater habitual mind-wandering.",
        Range=[1.0, 6.0],
        Source="MWQ — Escala Basal",
    ),
    "SRIS_reflection": _dd(
        "SRIS Reflection subscale",
        "Self-Reflection and Insight Scale (SRIS) — Reflection subscale. "
        "Mean of 11 items on a 1–6 Likert scale; higher = greater self-reflection.",
        Range=[1.0, 6.0],
        Source="SRIS — Escala Basal",
    ),
    "SRIS_insight": _dd(
        "SRIS Insight subscale",
        "Self-Reflection and Insight Scale (SRIS) — Insight subscale. "
        "Mean of 9 items on a 1–6 Likert scale; higher = greater self-insight.",
        Range=[1.0, 6.0],
        Source="SRIS — Escala Basal",
    ),
    "ADHD_inattention": _dd(
        "ADHD-RS Inattention subscale",
        "ADHD Rating Scale (ADHD-RS-IV) — Inattention subscale. "
        "Sum of 9 items (0–3 each); range 0–27. Higher = more inattentive symptoms.",
        Range=[0.0, 27.0],
        Source="ADHD-RS-IV — Escala Basal",
    ),
    "ADHD_hyperactivity": _dd(
        "ADHD-RS Hyperactivity/Impulsivity subscale",
        "ADHD Rating Scale (ADHD-RS-IV) — Hyperactivity/Impulsivity subscale. "
        "Sum of 9 items (0–3 each); range 0–27.",
        Range=[0.0, 27.0],
        Source="ADHD-RS-IV — Escala Basal",
    ),
    "ADHD_total": _dd(
        "ADHD-RS total score",
        "ADHD Rating Scale (ADHD-RS-IV) — Total score (Inattention + Hyperactivity). "
        "Range 0–54; higher = more ADHD symptoms.",
        Range=[0.0, 54.0],
        Source="ADHD-RS-IV — Escala Basal",
    ),
    "SSS_total": _dd(
        "SSS total score",
        "Sanz Schizotypy Scale (SSS) — Total score. Sum of all items.",
        Source="SSS — Escala Basal",
    ),
    "SSS_daydreaming": _dd(
        "SSS Daydreaming subscale",
        "Sanz Schizotypy Scale — Daydreaming subscale.",
        Source="SSS — Escala Basal",
    ),
    "SSS_absorption": _dd(
        "SSS Absorption subscale",
        "Sanz Schizotypy Scale — Absorption subscale.",
        Source="SSS — Escala Basal",
    ),
    "SSS_emotional": _dd(
        "SSS Emotional subscale",
        "Sanz Schizotypy Scale — Emotional subscale.",
        Source="SSS — Escala Basal",
    ),
    "SSS_suggestibility": _dd(
        "SSS Suggestibility subscale",
        "Sanz Schizotypy Scale — Suggestibility subscale.",
        Source="SSS — Escala Basal",
    ),
    "RCTQ_total": _dd(
        "RCTQ total score",
        "Racing and Crowded Thoughts Questionnaire (RCTQ) — Total score. Sum of all items. "
        "Higher scores indicate greater frequency of racing/crowded thought experiences.",
        Source="RCTQ — Escala Basal",
    ),
    "RCTQ_racing": _dd(
        "RCTQ Racing Thoughts subscale",
        "RCTQ — Racing Thoughts subscale (items 1–9). Sum score.",
        Source="RCTQ — Escala Basal",
    ),
    "RCTQ_crowded": _dd(
        "RCTQ Crowded Thoughts subscale",
        "RCTQ — Crowded Thoughts subscale (items 10–23). Sum score.",
        Source="RCTQ — Escala Basal",
    ),
    "RCTQ_overactivation": _dd(
        "RCTQ Overactivation subscale",
        "RCTQ — Cognitive Overactivation subscale (items 24–27). Sum score.",
        Source="RCTQ — Escala Basal",
    ),

    # --- Pre-session scales (session-level) ---
    "STAI_E": _dd(
        "STAI state anxiety score",
        "State-Trait Anxiety Inventory (STAI-E) — State subscale, administered before each experimental session. "
        "Sum of 20 items (1–4 each); range 20–80. Higher = greater state anxiety at that moment.",
        Range=[20.0, 80.0],
        Source="STAI — Escala Pre",
    ),
    "PANAS_PA": _dd(
        "PANAS Positive Affect score",
        "Positive and Negative Affect Schedule (PANAS) — Positive Affect subscale. "
        "Sum of 10 items (1–5 each); range 10–50. Higher = more positive affect at session time.",
        Range=[10.0, 50.0],
        Source="PANAS — Escala Pre",
    ),
    "PANAS_NA": _dd(
        "PANAS Negative Affect score",
        "Positive and Negative Affect Schedule (PANAS) — Negative Affect subscale. "
        "Sum of 10 items (1–5 each); range 10–50.",
        Range=[10.0, 50.0],
        Source="PANAS — Escala Pre",
    ),
    "PSS_total": _dd(
        "PSS-14 total score",
        "Perceived Stress Scale — 14-item version (PSS-14), administered before each session. "
        "Sum of 14 items (0–4 each); range 0–56. Higher = greater perceived stress.",
        Range=[0.0, 56.0],
        Source="PSS-14 — Escala Pre",
    ),
    "GSQS_15": _dd(
        "GSQS-15 total score",
        "Groningen Sleep Quality Scale — 15-item version (GSQS-15), administered before each session to assess "
        "quality of the prior night's sleep. Sum of 15 items (0–1 or 1–5 depending on item); higher = worse sleep.",
        Source="GSQS-15 — Escala Pre",
    ),

    # --- Post-session scales (session-level) ---
    "IMI_enjoyment": _dd(
        "IMI Enjoyment subscale",
        "Intrinsic Motivation Inventory (IMI) — Enjoyment/Interest subscale. "
        "Mean of items rated 1–7; higher = more enjoyment of the task.",
        Range=[1.0, 7.0],
        Source="IMI — Escala Post",
    ),
    "IMI_value": _dd(
        "IMI Value/Usefulness subscale",
        "Intrinsic Motivation Inventory (IMI) — Value/Usefulness subscale. "
        "Mean of items rated 1–7.",
        Range=[1.0, 7.0],
        Source="IMI — Escala Post",
    ),
    "IMI_choice": _dd(
        "IMI Perceived Choice subscale",
        "Intrinsic Motivation Inventory (IMI) — Perceived Choice subscale. "
        "Mean of items rated 1–7; higher = greater sense of autonomy.",
        Range=[1.0, 7.0],
        Source="IMI — Escala Post",
    ),
    "DEQ_feel": _dd(
        "DEQ Feel drug effect",
        "Drug Effects Questionnaire (DEQ) — 'Do you feel any drug effect?' "
        "Visual analogue scale 0–100; 0 = not at all, 100 = extremely.",
        Units="VAS 0–100",
        Source="DEQ — Escala Post",
    ),
    "DEQ_high": _dd(
        "DEQ High",
        "DEQ — 'Do you feel high?' VAS 0–100.",
        Units="VAS 0–100",
        Source="DEQ — Escala Post",
    ),
    "DEQ_dislike": _dd(
        "DEQ Dislike",
        "DEQ — 'Do you dislike the effects you are feeling?' VAS 0–100.",
        Units="VAS 0–100",
        Source="DEQ — Escala Post",
    ),
    "DEQ_like": _dd(
        "DEQ Like",
        "DEQ — 'Do you like the effects you are feeling?' VAS 0–100.",
        Units="VAS 0–100",
        Source="DEQ — Escala Post",
    ),
    "DEQ_more": _dd(
        "DEQ Want more",
        "DEQ — 'Would you like more of the drug you just took?' VAS 0–100.",
        Units="VAS 0–100",
        Source="DEQ — Escala Post",
    ),

    # --- Anthropometrics (used for pharmacokinetic weight-adjusted dosing) ---
    "dominant_hand": _dd(
        "Dominant hand",
        "Self-reported dominant hand.",
        Levels={"right": "Right-handed", "left": "Left-handed"},
    ),
    "weight_kg": _dd("Body weight", "Participant body weight.", Units="kg"),
    "height_m": _dd("Height", "Participant height.", Units="m"),
    "bmi": _dd(
        "Body mass index",
        "BMI computed as weight_kg / height_m². Used to compute weight-adjusted methylphenidate dose (0.3 mg/kg).",
        Units="kg/m²",
    ),

    # --- Study logistics ---
    "session_A_complete": _dd(
        "Session A complete",
        "Session A was fully completed (both SART tasks, probes, scales, and EEG recording).",
        Levels={"True": "Complete", "False": "Incomplete"},
    ),
    "session_B_complete": _dd(
        "Session B complete",
        "Session B was fully completed.",
        Levels={"True": "Complete", "False": "Incomplete"},
    ),
    "inter_session_days": _dd(
        "Days between sessions",
        "Number of calendar days between session A and session B.",
        Units="days",
    ),
    "both_sessions_complete": _dd(
        "Both sessions complete",
        "Both session A and session B were fully completed.",
        Levels={"True": "Both complete", "False": "At least one incomplete"},
    ),
    "exp_changes": _dd(
        "Experimental changes (text)",
        "Free-text notes on any deviations from the standard experimental protocol (e.g., technical issues, participant discomfort).",
    ),
    "date": _dd(
        "Session date",
        "Calendar date on which this session was conducted (ISO 8601 format where available).",
    ),
    "sleep_hours": _dd(
        "Sleep hours prior night",
        "Hours of sleep reported by the participant for the night before this session "
        "(also collected via the pre-session GSQS-15 administration).",
        Units="hours",
    ),
    "eeg_ok": _dd(
        "EEG recording OK",
        "EEG recording for this session was of acceptable quality and retained for EEG analyses.",
        Levels={"True": "Acceptable", "False": "Excluded or missing"},
    ),
    "exg5_ok": _dd(
        "ExG channel 5 OK",
        "ExG auxiliary channel 5 (typically used for an additional physiological signal) was recorded correctly.",
        Levels={"True": "OK", "False": "Issue or missing"},
    ),
    "pre_scales_ok": _dd(
        "Pre-session scales OK",
        "Pre-session questionnaires (STAI-E, PANAS, PSS, GSQS-15) were completed correctly for this session.",
        Levels={"True": "OK", "False": "Issue or missing"},
    ),
    "probe_training_ok": _dd(
        "Probe training OK",
        "The probe response training phase was completed successfully before this session.",
    ),
    "sart1_modality": _dd(
        "SART block 1 modality",
        "Stimulus modality for the first Sustained Attention to Response Task (SART) block in this session. "
        "Counterbalanced across sessions.",
        Levels={"visual": "Visual (digits on screen)", "auditory": "Auditory (spoken digits)"},
    ),
    "sart2_modality": _dd(
        "SART block 2 modality",
        "Stimulus modality for the second SART block. Opposite of sart1_modality within the same session.",
        Levels={"visual": "Visual", "auditory": "Auditory"},
    ),

    # --- Timing (session-level) ---
    "dose_time": _dd("Drug administration time", "Clock time at which the capsule (drug or placebo) was administered (HH:MM format)."),
    "sart1_time": _dd("SART block 1 start time", "Clock time at which the first SART block started (HH:MM)."),
    "resting_time": _dd("Resting-state start time", "Clock time at which the resting-state recording started (HH:MM)."),
    "narrative_time": _dd("Narrative task start time", "Clock time at which the narrative listening task started (HH:MM)."),
    "sart2_time": _dd("SART block 2 start time", "Clock time at which the second SART block started (HH:MM)."),
    "post_scales_time": _dd("Post-session scales start time", "Clock time at which post-session questionnaires were administered (HH:MM)."),
    "delta_min_dose_to_sart1": _dd(
        "Minutes from dose to SART block 1",
        "Elapsed time from capsule administration to start of SART block 1. "
        "Methylphenidate peak plasma concentration occurs approximately 60–120 min post-dose.",
        Units="minutes",
    ),
    "delta_min_dose_to_resting": _dd(
        "Minutes from dose to resting-state",
        "Elapsed time from capsule administration to start of resting-state recording.",
        Units="minutes",
    ),
    "delta_min_dose_to_narrative": _dd(
        "Minutes from dose to narrative task",
        "Elapsed time from capsule administration to start of narrative listening task.",
        Units="minutes",
    ),
    "delta_min_dose_to_sart2": _dd(
        "Minutes from dose to SART block 2",
        "Elapsed time from capsule administration to start of SART block 2.",
        Units="minutes",
    ),
    "delta_min_dose_to_post_scales": _dd(
        "Minutes from dose to post-session scales",
        "Elapsed time from capsule administration to start of post-session questionnaires.",
        Units="minutes",
    ),
    "eeg_power_ok": _dd(
        "EEG power quality OK",
        "EEG spectral power metrics passed quality thresholds in preprocessing.",
        Levels={"True": "OK", "False": "Failed quality check"},
    ),
    "obs": _dd(
        "Session observations (text)",
        "Free-text notes recorded by the experimenter about this session (technical issues, adverse effects, etc.).",
    ),

    # --- Experimental variables (session-level) ---
    "treatment": _dd(
        "Drug treatment",
        "Actual treatment received in this session, from sealed-envelope blinding records (blinding.csv). "
        "This is the authoritative source; it overrides any value derived from the Experimento spreadsheet "
        "which may contain transcription errors.",
        Levels=TREATMENT_LEVELS,
        Source="blinding.csv (sealed envelopes)",
    ),
    "belief": _dd(
        "Participant belief about treatment",
        "What the participant believed they received after this session (guessing phase), "
        "from post-study unblinding records (Unblinding.csv).",
        Levels=BELIEF_LEVELS,
        Source="Unblinding.csv",
    ),
}


# ---------------------------------------------------------------------------
# Participants data dictionary  (subject-level columns only)
# ---------------------------------------------------------------------------
# Inherits from METADATA_DD; extra entries for participant_id added below.

PARTICIPANTS_DD: dict[str, dict] = {
    "participant_id": _dd(
        "BIDS participant identifier",
        "Unique participant identifier in BIDS format (sub-XX, zero-padded to two digits). "
        "Maps to subject_id via participant_id = 'sub-' + str(subject_id).zfill(2).",
    ),
}
# Append all subject-level columns from the full data dictionary
_SUBJECT_CONSTANT_COLS = [col for col in METADATA_DD if col not in SESSION_LEVEL_COLS + ["session"]]
for _col in _SUBJECT_CONSTANT_COLS:
    PARTICIPANTS_DD[_col] = METADATA_DD[_col]


# =============================================================================
# Helper functions
# =============================================================================

def build_participants_tsv(meta: pd.DataFrame) -> pd.DataFrame:
    """Extract one row per subject from the long-format metadata.

    Parameters
    ----------
    meta : pd.DataFrame
        Full metadata (one row per subject × session).

    Returns
    -------
    pd.DataFrame
        One row per subject with BIDS participant_id as first column
        and all subject-level constant columns.
    """
    subject_cols = [c for c in meta.columns if c not in SESSION_LEVEL_COLS and c != "session"]
    parts = (
        meta[subject_cols]
        .drop_duplicates(subset="subject_id")
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    # Add BIDS participant_id column as first column
    parts.insert(
        0, "participant_id",
        parts["subject_id"].apply(lambda x: f"sub-{int(x):02d}"),
    )
    return parts


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """Load metadata and write BIDS companion files."""
    meta = pd.read_csv(METADATA_FILE)
    print(f"Loaded metadata: {meta.shape[0]} rows × {meta.shape[1]} cols")

    # --- metadata.json (sidecar for metadata.csv) ---
    # Verify coverage: every column in metadata.csv should be documented
    missing_docs = [c for c in meta.columns if c not in METADATA_DD]
    if missing_docs:
        print(f"WARNING: undocumented columns (add to METADATA_DD): {missing_docs}")

    with open(OUT_METADATA_DD, "w", encoding="utf-8") as f:
        json.dump(METADATA_DD, f, indent=2, ensure_ascii=False)
    print(f"✓ metadata.json  ({len(METADATA_DD)} columns documented)")

    # --- participants.tsv ---
    parts = build_participants_tsv(meta)
    parts.to_csv(OUT_PARTS_TSV, sep="\t", index=False)
    n_subj = len(parts)
    print(f"✓ participants.tsv ({n_subj} subjects × {parts.shape[1]} columns)")

    # --- participants.json ---
    # Keep only columns that appear in participants.tsv
    parts_dd = {col: PARTICIPANTS_DD[col] for col in parts.columns if col in PARTICIPANTS_DD}
    missing_parts_docs = [c for c in parts.columns if c not in parts_dd]
    if missing_parts_docs:
        print(f"WARNING: undocumented participants columns: {missing_parts_docs}")

    with open(OUT_PARTS_DD, "w", encoding="utf-8") as f:
        json.dump(parts_dd, f, indent=2, ensure_ascii=False)
    print(f"✓ participants.json ({len(parts_dd)} columns documented)")


if __name__ == "__main__":
    main()
