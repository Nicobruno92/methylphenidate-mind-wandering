"""
Quality-assurance reporter for the Pupil Preprocessing Pipeline.

Mirrors the pattern from gaze/preprocessing/utils/qa_report.py.

Usage
-----
    reporter = PupilQAReporter()
    reporter.start_subject("09", "b", "sartvisual")
    reporter.record_metric("selected_eye", "left")
    reporter.record_metric("left_pct_missing", 3.2)
    reporter.finish_subject(STATUS_SUCCESS)
    reporter.save(output_dir)   # writes qa_report.json + qa_report.html
"""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Status constants
# ---------------------------------------------------------------------------

STATUS_SUCCESS = "success"
STATUS_PARTIAL = "partial"
STATUS_ERROR   = "error"
STATUS_SKIPPED = "skipped"


# ---------------------------------------------------------------------------
# Per-subject record
# ---------------------------------------------------------------------------

class _SubjectRecord:
    def __init__(self, subject: str, session: str, task: str) -> None:
        self.subject = subject
        self.session = session
        self.task = task
        self.status: str = STATUS_ERROR
        self.messages: list[str] = []
        self.metrics: dict[str, Any] = {}
        self._t0 = time.time()

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "session": self.session,
            "task": self.task,
            "status": self.status,
            "duration_s": round(time.time() - self._t0, 2),
            "metrics": self.metrics,
            "messages": self.messages,
        }


# ---------------------------------------------------------------------------
# Main reporter
# ---------------------------------------------------------------------------

class PupilQAReporter:
    """Accumulates per-subject QA records and writes summary reports."""

    def __init__(self, prefix: str = "pupil_preprocessing") -> None:
        self._records: list[_SubjectRecord] = []
        self._current: _SubjectRecord | None = None
        self._pipeline_t0 = time.time()
        self.prefix = prefix

    def start_subject(self, subject: str, session: str, task: str) -> None:
        """Begin a new subject/session/task record."""
        if self._current is not None:
            self._current.messages.append("Warning: record closed automatically")
            self._records.append(self._current)
        self._current = _SubjectRecord(subject, session, task)

    def record_metric(self, name: str, value: Any) -> None:
        """Store a named scalar metric for the current subject."""
        if self._current is None:
            raise RuntimeError("Call start_subject() before record_metric().")
        self._current.metrics[name] = value

    def log_message(self, msg: str) -> None:
        """Append a free-text message to the current subject record."""
        if self._current is None:
            raise RuntimeError("Call start_subject() before log_message().")
        self._current.messages.append(msg)

    def finish_subject(
        self,
        status: str = STATUS_SUCCESS,
        message: str | None = None,
    ) -> None:
        """Close the current subject record."""
        if self._current is None:
            raise RuntimeError("No open subject record to finish.")
        self._current.status = status
        if message:
            self._current.messages.append(message)
        self._records.append(self._current)
        self._current = None

    # ------------------------------------------------------------------
    # Summary helpers
    # ------------------------------------------------------------------

    @property
    def n_success(self) -> int:
        return sum(1 for r in self._records if r.status == STATUS_SUCCESS)

    @property
    def n_error(self) -> int:
        return sum(1 for r in self._records if r.status == STATUS_ERROR)

    @property
    def n_skipped(self) -> int:
        return sum(1 for r in self._records if r.status == STATUS_SKIPPED)

    def summary_dict(self) -> dict:
        total_elapsed = round(time.time() - self._pipeline_t0, 2)
        return {
            "total_subjects": len(self._records),
            "success": self.n_success,
            "error": self.n_error,
            "skipped": self.n_skipped,
            "total_elapsed_s": total_elapsed,
            "records": [r.to_dict() for r in self._records],
        }

    def print_summary(self) -> None:
        title = self.prefix.replace("_", " ").upper()
        s = self.summary_dict()
        print("\n" + "=" * 60)
        print(f"{title} — QA SUMMARY")
        print("=" * 60)
        print(
            f"  Processed : {s['total_subjects']}  |  "
            f"OK: {s['success']}  "
            f"Error: {s['error']}  "
            f"Skipped: {s['skipped']}"
        )
        print(f"  Total time: {s['total_elapsed_s']:.1f} s")
        if s["error"] > 0:
            print("\n  Errors:")
            for r in self._records:
                if r.status == STATUS_ERROR:
                    print(f"    sub-{r.subject} ses-{r.session} {r.task}:")
                    for m in r.messages:
                        print(f"      • {m}")
        print("=" * 60)

    def save(self, output_dir: str | Path) -> None:
        """Write qa_report.json and qa_report.html to output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        summary = self.summary_dict()

        json_path = out / f"{self.prefix}_qa_report.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        html_path = out / f"{self.prefix}_qa_report.html"
        _write_html(summary, html_path, self.prefix)
        print(f"  QA report saved → {out}")

    def save_qa_summary_csv(
        self,
        qa_thresholds: dict[str, Any],
        output_dir: str | Path,
        variant_name: str = "",
    ) -> None:
        """
        Apply QA thresholds to all accumulated records and write a summary CSV
        and enhanced HTML dashboard.

        The CSV format is identical to the one produced by the standalone
        ``pupil_qa_audit.py`` script (which reads from the JSON after the
        fact), so ``00_prepare_pupil_dataset.py`` can consume either.

        Parameters
        ----------
        qa_thresholds : dict
            The ``qa_audit`` block from ``config.yaml``.
        output_dir : str or Path
            Directory in which to write ``qa_summary_pupil.csv`` and
            ``qa_summary_pupil.html``.  The same file is shared across
            variants (variant column disambiguates rows).
        variant_name : str
            Variant tag (e.g. ``"cleaned"``); written into the variant column.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        rows = []
        for rec in self._records:
            if rec.status != "success":
                continue
            m = rec.metrics
            eye = m.get("selected_eye", "left")
            pct_missing_sel = (
                float(m.get("left_pct_missing", 0.0))
                if eye == "left"
                else float(m.get("right_pct_missing", 0.0))
            )
            pct_blink = float(m.get("pct_blink_samples", 0.0))
            n_events = int(m.get("n_events", 0))
            valid_std = m.get("valid_signal_std_px")  # None if not computed

            fail_reasons, warn_reasons = _apply_qa_thresholds(
                pct_missing_sel, pct_blink, n_events, valid_std, qa_thresholds
            )
            passed = len(fail_reasons) == 0
            rows.append({
                "subject":               rec.subject,
                "session":               rec.session,
                "task":                  rec.task,
                "variant":               variant_name,
                "passed":                passed,
                "fail_reasons":          ", ".join(fail_reasons),
                "warn_reasons":          ", ".join(warn_reasons),
                "pct_missing_selected":  round(pct_missing_sel, 2),
                "pct_blink_samples":     round(pct_blink, 2),
                "n_events":              n_events,
                "valid_signal_std_px":   round(valid_std, 3) if valid_std is not None else "",
                "n_blinks_after_merge":  int(m.get("n_blinks_after_merge", 0)),
                "selected_eye":          eye,
            })

        # Append to or create the shared qa_summary_pupil.csv.
        # Rows from different variants accumulate in the same file so that
        # 00_prepare_pupil_dataset.py can filter by variant column.
        csv_path = out / "qa_summary_pupil.csv"
        fieldnames = list(rows[0].keys()) if rows else []

        if csv_path.exists() and fieldnames:
            # Remove existing rows for this variant and re-write the rest
            existing = []
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("variant") != variant_name:
                        existing.append(row)
            all_rows = existing + rows
        else:
            all_rows = rows

        if all_rows:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                writer.writeheader()
                writer.writerows(all_rows)

        # Write dedicated per-variant HTML dashboard
        html_path = out / "qa_summary_pupil.html"
        _write_qa_summary_html(all_rows, qa_thresholds, html_path, variant_name)

        n_pass = sum(1 for r in rows if r["passed"])
        n_fail = len(rows) - n_pass
        print(
            f"  QA summary ({variant_name or 'legacy'}): "
            f"{n_pass}/{len(rows)} passed, {n_fail} failed → {csv_path}"
        )
        if n_fail > 0:
            for r in rows:
                if not r["passed"]:
                    print(
                        f"    FAIL  sub-{r['subject']} ses-{r['session']} "
                        f"{r['task']}: {r['fail_reasons']}"
                    )


# ---------------------------------------------------------------------------
# HTML writer
# ---------------------------------------------------------------------------

def _status_color(status: str) -> str:
    return {
        STATUS_SUCCESS: "#2ecc71",
        STATUS_ERROR:   "#e74c3c",
        STATUS_SKIPPED: "#95a5a6",
    }.get(status, "#bdc3c7")


def _write_html(summary: dict, path: Path, prefix: str) -> None:
    rows = []
    for r in summary["records"]:
        color = _status_color(r["status"])
        metrics_str = ", ".join(f"{k}={v}" for k, v in r["metrics"].items())
        msgs_str = "<br>".join(r["messages"]) if r["messages"] else "—"
        rows.append(
            f"<tr>"
            f"<td>sub-{r['subject']}</td>"
            f"<td>ses-{r['session']}</td>"
            f"<td>{r['task']}</td>"
            f"<td style='color:{color};font-weight:bold'>{r['status']}</td>"
            f"<td>{r['duration_s']:.1f} s</td>"
            f"<td>{metrics_str}</td>"
            f"<td>{msgs_str}</td>"
            f"</tr>"
        )

    title = prefix.replace("_", " ").title()

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <title>{title} QA</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2em; }}
    h1 {{ color: #2c3e50; }}
    .summary {{ background: #ecf0f1; padding: 1em; border-radius: 4px; margin-bottom: 1em; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th {{ background: #2c3e50; color: white; padding: 8px; text-align: left; }}
    td {{ border: 1px solid #bdc3c7; padding: 8px; vertical-align: top; }}
    tr:nth-child(even) {{ background: #f9f9f9; }}
  </style>
</head>
<body>
  <h1>{title} — QA Report</h1>
  <div class='summary'>
    Total: {summary['total_subjects']} &nbsp;|&nbsp;
    <span style='color:#2ecc71'>&#10003; {summary['success']}</span> &nbsp;
    <span style='color:#e74c3c'>&#10007; {summary['error']}</span> &nbsp;
    <span style='color:#95a5a6'>&#8212; {summary['skipped']}</span>
    &nbsp;&nbsp;|&nbsp; {summary['total_elapsed_s']:.1f} s total
  </div>
  <table>
    <tr>
      <th>Subject</th><th>Session</th><th>Task</th>
      <th>Status</th><th>Time</th><th>Metrics</th><th>Messages</th>
    </tr>
    {''.join(rows)}
  </table>
</body>
</html>"""

    with open(path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# QA summary helpers (used by PupilQAReporter.save_qa_summary_csv)
# ---------------------------------------------------------------------------

def _apply_qa_thresholds(
    pct_missing_sel: float,
    pct_blink: float,
    n_events: int,
    valid_std: float | None,
    cfg: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """
    Apply QA thresholds and return ``(fail_reasons, warn_reasons)`` lists.

    Parameters
    ----------
    pct_missing_sel : float
        % missing samples in the selected eye.
    pct_blink : float
        % of recording in merged blink windows.
    n_events : int
        Number of BIDS events in the recording.
    valid_std : float or None
        Std of non-blink signal (``None`` → check skipped).
    cfg : dict
        The ``qa_audit`` block from ``config.yaml``.

    Returns
    -------
    fail_reasons : list[str]
    warn_reasons : list[str]
    """
    fail_reasons: list[str] = []
    warn_reasons: list[str] = []

    if pct_missing_sel > cfg.get("max_pct_missing_selected", 30.0):
        fail_reasons.append("high_missing")

    max_blink = cfg.get("max_pct_blink_samples", 40.0)
    warn_blink = cfg.get("warn_pct_blink_samples", 25.0)
    if pct_blink > max_blink:
        fail_reasons.append("high_blinks")
    elif pct_blink > warn_blink:
        warn_reasons.append("moderate_blinks")

    if n_events < cfg.get("min_n_events", 100):
        fail_reasons.append("low_events")

    flat_min_std = cfg.get("flat_signal_min_valid_std_px", 5.0)
    if valid_std is not None and valid_std < flat_min_std:
        fail_reasons.append("flat_signal")

    return fail_reasons, warn_reasons


def _write_qa_summary_html(
    rows: list[dict[str, Any]],
    qa_thresholds: dict[str, Any],
    path: Path,
    current_variant: str,
) -> None:
    """
    Write a colour-coded HTML dashboard from the consolidated QA summary rows.

    Parameters
    ----------
    rows : list[dict]
        All rows (all variants) from ``qa_summary_pupil.csv``.
    qa_thresholds : dict
        The ``qa_audit`` config block (for threshold display).
    path : Path
        Output HTML file path.
    current_variant : str
        Variant just processed (highlighted in the header).
    """
    n_total = len(rows)
    n_pass  = sum(1 for r in rows if str(r.get("passed", "False")) in ("True", "1", "true"))
    n_fail  = n_total - n_pass

    def _row_color(r: dict) -> str:
        passed = str(r.get("passed", "False")) in ("True", "1", "true")
        if not passed:
            return "#fdd"
        warn = str(r.get("warn_reasons", "")).strip()
        return "#ffe" if warn else "#dfd"

    cols = [
        "subject", "session", "task", "variant",
        "passed", "fail_reasons", "warn_reasons",
        "pct_missing_selected", "pct_blink_samples",
        "valid_signal_std_px", "n_events", "n_blinks_after_merge",
    ]
    header = "".join(f"<th>{c}</th>" for c in cols)

    table_rows_html = []
    for r in rows:
        color = _row_color(r)
        cells = []
        for c in cols:
            val = r.get(c, "")
            if c == "passed":
                val = "✓" if str(val) in ("True", "1", "true") else "✗"
            cells.append(f"<td>{val}</td>")
        table_rows_html.append(
            f"<tr style='background:{color}'>{''.join(cells)}</tr>"
        )

    thr = qa_thresholds
    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <title>Pupil QA Summary — Wandering Mind</title>
  <style>
    body  {{ font-family: Arial, sans-serif; margin: 20px; color: #222; }}
    h1    {{ color: #333; margin-bottom: 4px; }}
    .meta {{ color: #666; font-size: 13px; margin-bottom: 14px; }}
    .summary    {{ background: #f5f5f5; padding: 10px 14px; margin-bottom: 12px;
                   border-radius: 4px; border-left: 4px solid #999; }}
    .thresholds {{ background: #eef; padding: 10px 14px; margin-bottom: 18px;
                   border-radius: 4px; border-left: 4px solid #6688cc;
                   font-size: 13px; }}
    table {{ border-collapse: collapse; font-size: 12px; }}
    th, td {{ border: 1px solid #ccc; padding: 4px 9px; text-align: left; }}
    th {{ background: #ddd; font-weight: bold; }}
  </style>
</head>
<body>
  <h1>Pupil QA Summary</h1>
  <p class='meta'>
    Pipeline: Wandering Mind — Pupillometry Preprocessing<br>
    Last variant processed: <strong>{current_variant or "legacy"}</strong>
  </p>
  <div class='summary'>
    <strong>All variants combined:</strong> {n_pass}/{n_total} recordings passed
    ({n_fail} failed). &nbsp; Row colours:
    <span style='background:#dfd;padding:1px 6px'>pass</span>
    <span style='background:#ffe;padding:1px 6px'>warn</span>
    <span style='background:#fdd;padding:1px 6px'>fail</span>
  </div>
  <div class='thresholds'>
    <strong>Thresholds:</strong>
    max_pct_missing_selected={thr.get('max_pct_missing_selected', '—')}% &nbsp;|&nbsp;
    max_pct_blink_samples={thr.get('max_pct_blink_samples', '—')}% &nbsp;|&nbsp;
    warn_pct_blink_samples={thr.get('warn_pct_blink_samples', '—')}% &nbsp;|&nbsp;
    min_n_events={thr.get('min_n_events', '—')} &nbsp;|&nbsp;
    flat_signal_min_valid_std_px={thr.get('flat_signal_min_valid_std_px', '—')}
  </div>
  <table>
    <tr>{header}</tr>
    {''.join(table_rows_html)}
  </table>
</body>
</html>"""

    with open(path, "w") as f:
        f.write(html)
