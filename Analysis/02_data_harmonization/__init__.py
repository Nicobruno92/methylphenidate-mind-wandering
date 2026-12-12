"""
Wandering Mind Data Harmonization Package

This package provides tools for harmonizing raw XDF/LSL EEG data
into BIDS-compliant format for the wandering mind study.

Main components:
- data_harmonization.py: Main pipeline script
- io_helpers.py: I/O utilities (MontageHelper, DataFinder)
- bids_compliance.py: BIDS I/O wrapper
- config.yaml: Configuration file

Usage:
    python data_harmonization.py --config config.yaml
"""

# Lazy imports to avoid circular dependencies
__all__ = [
    "load_config",
    "process_subject_session_task",
    "process_all",
    "DataFinder",
    "MontageHelper",
    "BIDSComplianceHarmonized",
]


def __getattr__(name):
    """Lazy import to avoid import conflicts."""
    if name in ("load_config", "process_subject_session_task", "process_all"):
        from . import data_harmonization as dh
        return getattr(dh, name)
    elif name in ("DataFinder", "MontageHelper"):
        from .utils import io_helpers as ioh
        return getattr(ioh, name)
    elif name == "BIDSComplianceHarmonized":
        from .utils.bids_compliance_harmonized import BIDSComplianceHarmonized
        return BIDSComplianceHarmonized
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
