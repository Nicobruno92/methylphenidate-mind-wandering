"""
Quality-assurance report for the Gaze Preprocessing Pipeline.

Mirrors the pattern from data_harmonization/utils/qa_report.py.

Usage
-----
    reporter = GazeQAReporter()
    reporter.start_subject("06", "a", "sartvisual")
    reporter.record_metric("n_samples", 604235)
    reporter.record_metric("bad_samples_pct", 1.0)
    reporter.finish_subject(status="success")
    reporter.save(output_dir)  # writes qa_report.json + qa_report.html
"""

from __future__ import annotations

import csv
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

class GazeQAReporter:
    """
    Accumulates per-subject QA records and writes summary reports.
    """

    def __init__(self) -> None:
        self._records: list[_SubjectRecord] = []
        self._current: _SubjectRecord | None = None
        self._pipeline_t0 = time.time()

    # ------------------------------------------------------------------
    # Recording API
    # ------------------------------------------------------------------

    def start_subject(self, subject: str, session: str, task: str) -> None:
        """Begin a new subject/session/task record."""
        if self._current is not None:
            # Automatically close any open record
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
        """
        Close the current subject record.

        Parameters
        ----------
        status : "success" | "partial" | "error" | "skipped"
        message : optional final message appended to the record
        """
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
    def n_partial(self) -> int:
        return sum(1 for r in self._records if r.status == STATUS_PARTIAL)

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
            "partial": self.n_partial,
            "error": self.n_error,
            "skipped": self.n_skipped,
            "total_elapsed_s": total_elapsed,
            "records": [r.to_dict() for r in self._records],
        }

    def print_summary(self) -> None:
        s = self.summary_dict()
        print("\n" + "=" * 60)
        print("GAZE PREPROCESSING — QA SUMMARY")
        print("=" * 60)
        print(
            f"  Processed : {s['total_subjects']}  |  "
            f"OK: {s['success']}  "
            f"Partial: {s['partial']}  "
            f"Error: {s['error']}  "
            f"Skipped: {s['skipped']}"
        )
        print(f"  Total time: {s['total_elapsed_s']:.1f} s")
        if s["error"] > 0 or s["partial"] > 0:
            print("\n  Issues:")
            for r in self._records:
                if r.status in (STATUS_ERROR, STATUS_PARTIAL):
                    print(f"    sub-{r.subject} ses-{r.session} {r.task}: {r.status}")
                    for m in r.messages:
                        print(f"      • {m}")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, output_dir: str | Path) -> None:
        """
        Write qa_report.json and qa_report.html to *output_dir*.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        summary = self.summary_dict()

        # JSON
        json_path = out / "qa_report.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        # Simple HTML
        html_path = out / "qa_report.html"
        _write_html(summary, html_path)

        print(f"  QA report saved → {out}")

    def save_qa_summary_csv(
        self,
        qa_thresholds: dict[str, Any],
        output_dir: str | Path,
    ) -> None:
        """
        Apply QA thresholds to all accumulated records and write
        ``qa_summary_gaze.csv`` and ``qa_summary_gaze.html``.

        The CSV format mirrors ``gaze_qa_audit.py`` so that
        ``00_prepare_gaze_dataset.py`` can consume either source.

        Parameters
        ----------
        qa_thresholds : dict
            The ``qa_audit`` block from ``config.yaml``.
        output_dir : str or Path
            Directory in which to write the summary files.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        rows = []
        for rec in self._records:
            if rec.status != "success":
                continue
            m = rec.metrics
            bad_pct      = float(m.get("bad_samples_pct", 0.0))
            calib_err    = m.get("calib_ave_error_px")
            n_events     = int(m.get("n_events", 0))
            x_std        = m.get("gaze_valid_x_std")
            y_std        = m.get("gaze_valid_y_std")

            fail_reasons, warn_reasons = _apply_qa_thresholds(
                bad_pct, calib_err, n_events, x_std, y_std, qa_thresholds
            )
            passed = len(fail_reasons) == 0
            rows.append({
                "subject":           rec.subject,
                "session":           rec.session,
                "task":              rec.task,
                "passed":            passed,
                "fail_reasons":      ", ".join(fail_reasons),
                "warn_reasons":      ", ".join(warn_reasons),
                "bad_samples_pct":   round(bad_pct, 2),
                "calib_ave_error_px": round(float(calib_err), 1) if calib_err is not None else "",
                "n_events":          n_events,
                "gaze_valid_x_std":  round(float(x_std), 5) if x_std is not None else "",
                "gaze_valid_y_std":  round(float(y_std), 5) if y_std is not None else "",
            })

        csv_path = out / "qa_summary_gaze.csv"
        if rows:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        html_path = out / "qa_summary_gaze.html"
        _write_qa_summary_html(rows, qa_thresholds, html_path)

        n_pass = sum(1 for r in rows if r["passed"])
        n_fail = len(rows) - n_pass
        print(
            f"  Gaze QA summary: {n_pass}/{len(rows)} passed, "
            f"{n_fail} failed → {csv_path}"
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
        STATUS_PARTIAL: "#f39c12",
        STATUS_ERROR:   "#e74c3c",
        STATUS_SKIPPED: "#95a5a6",
    }.get(status, "#bdc3c7")


def _write_html(summary: dict, path: Path) -> None:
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

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <title>Gaze Preprocessing QA</title>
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
  <h1>Gaze Preprocessing — QA Report</h1>
  <div class='summary'>
    Total: {summary['total_subjects']} &nbsp;|&nbsp;
    <span style='color:#2ecc71'>&#10003; {summary['success']}</span> &nbsp;
    <span style='color:#f39c12'>&#9888; {summary['partial']}</span> &nbsp;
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
# QA threshold helpers
# ---------------------------------------------------------------------------

def _apply_qa_thresholds(
    bad_pct: float,
    calib_err: float | None,
    n_events: int,
    x_std: float | None,
    y_std: float | None,
    cfg: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """
    Apply gaze QA thresholds; return ``(fail_reasons, warn_reasons)``.

    Parameters
    ----------
    bad_pct : float
        Percentage of samples flagged as bad (out-of-screen + tracking loss).
    calib_err : float or None
        Calibration ave_error_px from ``*_calib.json``; ``None`` if missing.
    n_events : int
        Number of BIDS events in the recording.
    x_std, y_std : float or None
        Std of valid-sample gaze X / Y (normalized 0–1); ``None`` if not
        computed (insufficient valid samples).
    cfg : dict
        The ``qa_audit`` block from ``config.yaml``.

    Returns
    -------
    fail_reasons : list[str]
    warn_reasons : list[str]
    """
    fail_reasons: list[str] = []
    warn_reasons: list[str] = []

    max_bad  = cfg.get("max_bad_samples_pct",  70.0)
    warn_bad = cfg.get("warn_bad_samples_pct", 50.0)
    if bad_pct > max_bad:
        fail_reasons.append("high_bad_samples")
    elif bad_pct > warn_bad:
        warn_reasons.append("moderate_bad_samples")

    max_calib  = cfg.get("max_calib_error_px",  200.0)
    warn_calib = cfg.get("warn_calib_error_px", 100.0)
    if calib_err is not None:
        if calib_err > max_calib:
            fail_reasons.append("poor_calibration")
        elif calib_err > warn_calib:
            warn_reasons.append("moderate_calibration")

    if n_events < cfg.get("min_n_events", 100):
        fail_reasons.append("low_events")

    flat_x = cfg.get("flat_gaze_min_x_std", 0.003)
    flat_y = cfg.get("flat_gaze_min_y_std", 0.008)
    if (x_std is not None and x_std < flat_x) or (y_std is not None and y_std < flat_y):
        fail_reasons.append("flat_gaze")

    return fail_reasons, warn_reasons


def _write_qa_summary_html(
    rows: list[dict[str, Any]],
    qa_thresholds: dict[str, Any],
    path: Path,
) -> None:
    """Write a colour-coded HTML dashboard for gaze QA summary."""
    n_total = len(rows)
    n_pass  = sum(1 for r in rows if r.get("passed") is True)
    n_fail  = n_total - n_pass

    def _row_color(r: dict) -> str:
        if not r.get("passed"):
            return "#fdd"
        return "#ffe" if str(r.get("warn_reasons", "")).strip() else "#dfd"

    cols = [
        "subject", "session", "task", "passed",
        "fail_reasons", "warn_reasons",
        "bad_samples_pct", "calib_ave_error_px",
        "gaze_valid_x_std", "gaze_valid_y_std", "n_events",
    ]
    header = "".join(f"<th>{c}</th>" for c in cols)
    table_rows = []
    for r in rows:
        color = _row_color(r)
        cells = []
        for c in cols:
            val = r.get(c, "")
            if c == "passed":
                val = "✓" if val else "✗"
            cells.append(f"<td>{val}</td>")
        table_rows.append(f"<tr style='background:{color}'>{''.join(cells)}</tr>")

    thr = qa_thresholds
    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <title>Gaze QA Summary — Wandering Mind</title>
  <style>
    body  {{ font-family: Arial, sans-serif; margin: 20px; color: #222; }}
    h1    {{ color: #333; margin-bottom: 4px; }}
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
  <h1>Gaze QA Summary</h1>
  <div class='summary'>
    <strong>Summary:</strong> {n_pass}/{n_total} recordings passed QA
    ({n_fail} failed). &nbsp; Row colours:
    <span style='background:#dfd;padding:1px 6px'>pass</span>
    <span style='background:#ffe;padding:1px 6px'>warn</span>
    <span style='background:#fdd;padding:1px 6px'>fail</span>
  </div>
  <div class='thresholds'>
    <strong>Thresholds (calibrated on N=138 sessions):</strong><br>
    max_bad_samples_pct={thr.get('max_bad_samples_pct','—')}%
    (warn={thr.get('warn_bad_samples_pct','—')}%)
    &nbsp;|&nbsp;
    max_calib_error_px={thr.get('max_calib_error_px','—')}px
    (warn={thr.get('warn_calib_error_px','—')}px)
    &nbsp;|&nbsp;
    min_n_events={thr.get('min_n_events','—')}
    &nbsp;|&nbsp;
    flat_gaze: x&lt;{thr.get('flat_gaze_min_x_std','—')} / y&lt;{thr.get('flat_gaze_min_y_std','—')}
  </div>
  <table>
    <tr>{header}</tr>
    {''.join(table_rows)}
  </table>
</body>
</html>"""

    with open(path, "w") as f:
        f.write(html)
