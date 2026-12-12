"""
Configuration loader for the EEG markers analysis pipeline.

Reads config.yaml and exposes all parameters as module-level constants.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# ---------------------------------------------------------------------------
# Locate repository root and config file
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent          # utils/
_ANALYSIS_DIR = _THIS_DIR.parent                     # markers_analysis/
REPO_ROOT = _ANALYSIS_DIR.parent.parent.parent       # wandering-mind/

CONFIG_FILE = _ANALYSIS_DIR / "config.yaml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load YAML file and return as dict."""
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


_cfg = _load_yaml(CONFIG_FILE)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

FEATURES_DIR: Path = REPO_ROOT / _cfg["data"]["features_dir"]
TREATMENT_FILE: Path = REPO_ROOT / _cfg["data"]["treatment_file"]
OUTPUT_BASE: Path = REPO_ROOT / _cfg["data"]["output_base"]

CONFIRMATORY_OUTPUT_DIR: Path = OUTPUT_BASE / "confirmatory"
CONFIRMATORY_FIGURES_DIR: Path = CONFIRMATORY_OUTPUT_DIR / "figures"
CONFIRMATORY_STATS_DIR: Path = CONFIRMATORY_OUTPUT_DIR / "stats"

EXPLORATORY_OUTPUT_DIR: Path = OUTPUT_BASE / "exploratory"
EXPLORATORY_FIGURES_DIR: Path = EXPLORATORY_OUTPUT_DIR / "figures"
EXPLORATORY_STATS_DIR: Path = EXPLORATORY_OUTPUT_DIR / "stats"

# ---------------------------------------------------------------------------
# Subjects / Sessions / Tasks
# ---------------------------------------------------------------------------

SUBJECTS: Optional[List[str]] = _cfg.get("subjects")   # None → all on disk
SESSIONS: List[str] = _cfg["sessions"]
TASKS: List[str] = _cfg["tasks"]

# ---------------------------------------------------------------------------
# QA filter (preprocessing pass/fail)
# ---------------------------------------------------------------------------

QA_FILTER_CONFIG: Dict[str, Any] = _cfg.get("qa_filter", {}) or {}
QA_SUMMARY_FILE: Optional[Path] = (
    REPO_ROOT / QA_FILTER_CONFIG["qa_summary_file"]
    if QA_FILTER_CONFIG.get("qa_summary_file") else None
)
# exclude_on : "none" | "any" | list[str]
QA_EXCLUDE_ON: Any = QA_FILTER_CONFIG.get("exclude_on", "none")
QA_ON_MISSING: str = QA_FILTER_CONFIG.get("on_missing_qa", "exclude")

# ---------------------------------------------------------------------------
# Mental states
# ---------------------------------------------------------------------------

MENTAL_STATE_MAPPING: Dict[str, str] = _cfg["mental_state_mapping"]
KEY_MENTAL_STATES: List[str] = _cfg["key_mental_states"]
REFERENCE_MENTAL_STATE: str = _cfg["reference_mental_state"]
REFERENCE_TREATMENT: str = _cfg.get("reference_treatment", "Placebo")

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

MARKERS_CONFIG: Dict[str, Dict[str, Any]] = _cfg["markers"]

# Convenience: split by analysis type
CONFIRMATORY_MARKERS: List[str] = [
    name for name, mc in MARKERS_CONFIG.items()
    if mc.get("analysis_type") == "confirmatory" and mc.get("enabled", True)
]
EXPLORATORY_MARKERS: List[str] = [
    name for name, mc in MARKERS_CONFIG.items()
    if mc.get("analysis_type") == "exploratory" and mc.get("enabled", True)
]
ALL_ENABLED_MARKERS: List[str] = CONFIRMATORY_MARKERS + EXPLORATORY_MARKERS

# ---------------------------------------------------------------------------
# Outlier detection
# ---------------------------------------------------------------------------

OUTLIER_CONFIG: Dict[str, Any] = _cfg.get("outliers", {})
OUTLIER_METHOD: str = OUTLIER_CONFIG.get("method", "iqr")
OUTLIER_THRESHOLD: float = OUTLIER_CONFIG.get("threshold", 3.0)
OUTLIER_SCOPE: str = OUTLIER_CONFIG.get("scope", "within_subject")
PARTICIPANT_EXCLUSION_SD: Optional[float] = OUTLIER_CONFIG.get("participant_exclusion_sd", 3.0)
MIN_PROBES_AFTER_REMOVAL: int = OUTLIER_CONFIG.get("min_probes_after_removal", 5)

# ---------------------------------------------------------------------------
# Statistical model
# ---------------------------------------------------------------------------

MODEL_CONFIG: Dict[str, Any] = _cfg["model"]
LMM_RANDOM_EFFECTS: str = MODEL_CONFIG["random_effects"]
LMM_GROUPS: str = MODEL_CONFIG["groups"]
LMM_OPTIMIZER: str = MODEL_CONFIG["optimizer"]
LMM_NORMALIZE: Any = MODEL_CONFIG["normalize"]  # bool or "global"
LMM_MIN_OBSERVATIONS: int = MODEL_CONFIG["min_observations"]
LMM_MIN_PROBES_PER_SESSION: Optional[int] = MODEL_CONFIG.get("min_probes_per_session")
LMM_STRATIFY_BY_TASK: bool = bool(MODEL_CONFIG.get("stratify_by_task", False))

# ---------------------------------------------------------------------------
# Multiple comparison correction
# ---------------------------------------------------------------------------

CORRECTION_CONFIG: Dict[str, Any] = _cfg["correction"]
CORRECTION_METHOD: str = CORRECTION_CONFIG["method"]
CORRECTION_ALPHA: float = CORRECTION_CONFIG["alpha"]

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

VIZ_CONFIG: Dict[str, Any] = _cfg["visualization"]
DPI: int = VIZ_CONFIG["dpi"]
TREATMENT_PALETTE: List[str] = VIZ_CONFIG["treatment_palette"]
EFFECT_COLORS: Dict[str, str] = VIZ_CONFIG["effect_colors"]
