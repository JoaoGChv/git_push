"""
src/reporting/report_generator.py
===================================
Validation Report Generator
----------------------------
Consumes the JSON output of ``run_validation.py`` and produces:

  1. A machine-readable ``validation_report.json`` (already written by runner)
  2. A rich HTML report with colour-coded pass/fail badges and metric charts
  3. Per-method matplotlib figures saved as PNGs

Design pattern: Builder (fluent API to compose report sections).
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")  # headless
from rich.console import Console

console = Console()


# ── Data model ────────────────────────────────────────────────────────────────
@dataclass
class MethodResult:
    method: str
    status: str           # "PASS" | "FAIL"
    metrics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MethodResult":
        status = d.get("status", "FAIL")
        method = d.get("method", d.get("key", "UNKNOWN"))
        metrics = {k: v for k, v in d.items() if k not in ("method", "status")}
        return cls(method=method, status=status, metrics=metrics)


# ── Chart helpers ─────────────────────────────────────────────────────────────
def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _build_pass_fail_chart(results: list[MethodResult]) -> str:
    methods = [r.method.split("_", 1)[-1] for r in results]
    colours = ["#22c55e" if r.status == "PASS" else "#ef4444" for r in results]
    values = [1.0] * len(results)

    fig, ax = plt.subplots(figsize=(max(8, len(results) * 0.9), 3),
                           facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    bars = ax.bar(methods, values, color=colours, edgecolor="#334155", linewidth=0.8)
    ax.set_ylim(0, 1.4)
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    for bar, r in zip(bars, results):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            1.08,
            r.status,
            ha="center", va="bottom",
            fontsize=8, fontweight="bold",
            color="#22c55e" if r.status == "PASS" else "#ef4444",
        )
    ax.set_title("Validation Status — All Methods", color="#e2e8f0",
                 fontsize=11, pad=10)
    fig.tight_layout()
    return _fig_to_b64(fig)


def _build_physics_chart(results: list[MethodResult]) -> str:
    """Bar chart of key numeric physics metrics."""
    labels, values = [], []

    for r in results:
        if "restitution_coefficient" in r.metrics:
            labels.append("M11 Restitution e")
            values.append(float(r.metrics["restitution_coefficient"]))
        if "static_friction_set" in r.metrics:
            labels.append("M08 μ-static")
            values.append(float(r.metrics["static_friction_set"]))
        if "dynamic_friction_set" in r.metrics:
            labels.append("M08 μ-dynamic")
            values.append(float(r.metrics["dynamic_friction_set"]))
        if "density_kg_m3" in r.metrics:
            labels.append("M07 Density (kg/m³÷1000)")
            values.append(float(r.metrics["density_kg_m3"]) / 1000.0)

    if not labels:
        return ""

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4),
                           facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    ax.bar(labels, values, color="#38bdf8", edgecolor="#0ea5e9", linewidth=0.8)
    ax.set_title("Physics Parameters (normalised)", color="#e2e8f0",
                 fontsize=10, pad=8)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    ax.xaxis.set_tick_params(rotation=20)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return _fig_to_b64(fig)


def _build_m11_bounce_chart(results: list[MethodResult]) -> str:
    """Measured vs analytical bounce height for M11."""
    m11 = next((r for r in results if "measured_bounce_m" in r.metrics), None)
    if m11 is None:
        return ""

    measured = float(m11.metrics.get("measured_bounce_m", 0))
    analytical = float(m11.metrics.get("analytical_bounce_m", 0))
    drop = float(m11.metrics.get("drop_height_m", 1.0))

    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    bars = ax.bar(
        ["Drop height", "Analytical\nbounce", "Measured\nbounce"],
        [drop, analytical, measured],
        color=["#64748b", "#38bdf8", "#22c55e"],
        edgecolor="#334155", linewidth=0.8,
    )
    ax.set_ylabel("Height (m)", color="#94a3b8")
    ax.set_title("M11 Restitution — Bounce Validation", color="#e2e8f0",
                 fontsize=10, pad=8)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return _fig_to_b64(fig)


# ── HTML Builder ──────────────────────────────────────────────────────────────
class ReportBuilder:
    """
    Fluent builder that accumulates HTML sections and emits the final report.

    Usage
    -----
        builder = ReportBuilder(results)
        builder.add_summary().add_charts().add_method_details()
        builder.write("data/processed/report.html")
    """

    _CSS = """
    :root {
      --bg: #0f172a; --surface: #1e293b; --border: #334155;
      --text: #e2e8f0; --muted: #94a3b8;
      --green: #22c55e; --red: #ef4444; --blue: #38bdf8; --amber: #f59e0b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: var(--bg); color: var(--text); font-family: 'JetBrains Mono', monospace, sans-serif; padding: 2rem; }
    h1 { font-size: 1.6rem; color: var(--blue); margin-bottom: .25rem; }
    h2 { font-size: 1.1rem; color: var(--muted); font-weight: 500; margin: 1.5rem 0 .75rem; border-bottom: 1px solid var(--border); padding-bottom: .4rem; }
    h3 { font-size: .9rem; color: var(--blue); margin-bottom: .5rem; }
    .meta { color: var(--muted); font-size: .8rem; margin-bottom: 2rem; }
    .badge { display: inline-block; padding: .2rem .6rem; border-radius: 4px; font-size: .75rem; font-weight: 700; }
    .pass { background: #14532d; color: var(--green); }
    .fail { background: #450a0a; color: var(--red); }
    .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1rem; text-align: center; }
    .card-value { font-size: 2rem; font-weight: 700; }
    .card-label { font-size: .75rem; color: var(--muted); margin-top: .25rem; }
    .chart-row { display: flex; flex-wrap: wrap; gap: 1.5rem; margin-bottom: 2rem; }
    .chart-row img { border-radius: 8px; border: 1px solid var(--border); max-width: 100%; }
    table { width: 100%; border-collapse: collapse; font-size: .82rem; }
    th { background: var(--surface); color: var(--muted); text-align: left; padding: .5rem .75rem; border-bottom: 1px solid var(--border); }
    td { padding: .5rem .75rem; border-bottom: 1px solid var(--border); vertical-align: top; }
    tr:hover td { background: #1e2d3d; }
    .metric-key { color: var(--muted); }
    .metric-val { color: var(--amber); font-family: monospace; }
    footer { margin-top: 3rem; color: var(--muted); font-size: .75rem; border-top: 1px solid var(--border); padding-top: 1rem; }
    """

    def __init__(self, results: list[MethodResult]) -> None:
        self._results = results
        self._sections: list[str] = []
        self._ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ── fluent builders ───────────────────────────────────────────────────────
    def add_summary(self) -> "ReportBuilder":
        total = len(self._results)
        passed = sum(1 for r in self._results if r.status == "PASS")
        failed = total - passed
        pct = int(passed / total * 100) if total else 0
        colour = "#22c55e" if failed == 0 else "#f59e0b" if passed > 0 else "#ef4444"

        self._sections.append(f"""
        <div class="summary-grid">
          <div class="card">
            <div class="card-value" style="color:{colour}">{pct}%</div>
            <div class="card-label">Pass Rate</div>
          </div>
          <div class="card">
            <div class="card-value" style="color:#22c55e">{passed}</div>
            <div class="card-label">Passed</div>
          </div>
          <div class="card">
            <div class="card-value" style="color:#ef4444">{failed}</div>
            <div class="card-label">Failed</div>
          </div>
          <div class="card">
            <div class="card-value" style="color:#38bdf8">{total}</div>
            <div class="card-label">Total Methods</div>
          </div>
        </div>
        """)
        return self

    def add_charts(self) -> "ReportBuilder":
        charts_html = ['<h2>📊 Validation Charts</h2><div class="chart-row">']

        b64 = _build_pass_fail_chart(self._results)
        charts_html.append(f'<img src="data:image/png;base64,{b64}" alt="pass/fail">')

        phy_b64 = _build_physics_chart(self._results)
        if phy_b64:
            charts_html.append(f'<img src="data:image/png;base64,{phy_b64}" alt="physics">')

        m11_b64 = _build_m11_bounce_chart(self._results)
        if m11_b64:
            charts_html.append(f'<img src="data:image/png;base64,{m11_b64}" alt="m11 bounce">')

        charts_html.append("</div>")
        self._sections.append("\n".join(charts_html))
        return self

    def add_method_details(self) -> "ReportBuilder":
        rows = []
        for r in self._results:
            badge_cls = "pass" if r.status == "PASS" else "fail"
            metrics_html = "".join(
                f'<span class="metric-key">{k}</span>: '
                f'<span class="metric-val">{v}</span><br>'
                for k, v in r.metrics.items()
                if not isinstance(v, (list, dict))
            )
            rows.append(f"""
            <tr>
              <td><strong>{r.method}</strong></td>
              <td><span class="badge {badge_cls}">{r.status}</span></td>
              <td>{metrics_html or "—"}</td>
            </tr>""")

        self._sections.append(f"""
        <h2>🔬 Method Details</h2>
        <table>
          <thead>
            <tr><th>Method</th><th>Status</th><th>Metrics</th></tr>
          </thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
        """)
        return self

    # ── emit ──────────────────────────────────────────────────────────────────
    def build(self) -> str:
        body = "\n".join(self._sections)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>DTVF Validation Report</title>
  <style>{self._CSS}</style>
</head>
<body>
  <h1>🤖 DTVF — Validation Report</h1>
  <p class="meta">Generated: {self._ts} &nbsp;|&nbsp; Replica Dataset: room_0</p>
  {body}
  <footer>Digital Twin Visual-Física Validation Framework &nbsp;·&nbsp; dtvf v0.1.0</footer>
</body>
</html>"""

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.build())
        console.print(f"[bold green]✓ HTML report → {path}")
        return path


# ── convenience function ──────────────────────────────────────────────────────
def generate_report(
    json_path: Path = Path("data/processed/validation_report.json"),
    html_path: Path = Path("data/processed/validation_report.html"),
) -> Path:
    """Load JSON results and produce the full HTML report."""
    raw: list[dict] = json.loads(json_path.read_text())
    results = [MethodResult.from_dict(d) for d in raw]

    builder = ReportBuilder(results)
    builder.add_summary().add_charts().add_method_details()
    return builder.write(html_path)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Generate DTVF HTML report from JSON.")
    p.add_argument("--json", type=Path, default=Path("data/processed/validation_report.json"))
    p.add_argument("--html", type=Path, default=Path("data/processed/validation_report.html"))
    args = p.parse_args()
    generate_report(args.json, args.html)
