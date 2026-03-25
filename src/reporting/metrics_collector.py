"""
src/reporting/metrics_collector.py
====================================
Metrics Collector — Adequacy Matrix Scoring
--------------------------------------------
Maintains a time-series log of all validation runs and computes
an **Adequacy Score** per method category based on the pre-defined
pass/fail matrices.

Adequacy Matrix Definition
--------------------------
Each method has a maximum score. The final score is the weighted
average across visual and physics categories.

    Visual   (M01–M05) : max 20 pts each  →  100 pts total
    Physics  (M06–M11) : max 20 pts each  →  120 pts total (6 methods)
    Overall adequacy   = (visual_pts + physics_pts) / (100 + 120) × 100 %

Design pattern: Observer (subscribes to EventBus for live scoring).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

console = Console()


# ── Adequacy matrix constants ─────────────────────────────────────────────────
METHOD_MAX_SCORES: dict[str, float] = {
    "M01_Glass":       20.0,
    "M02_Metal":       20.0,
    "M03_Floor":       20.0,
    "M04_Vegetation":  20.0,
    "M05_Concrete":    20.0,
    "M06_Collision":   20.0,
    "M07_Density":     20.0,
    "M08_Friction":    20.0,
    "M09_Stress":      20.0,
    "M10_Temperature": 20.0,
    "M11_Restitution": 20.0,
}

VISUAL_METHODS  = {"M01_Glass", "M02_Metal", "M03_Floor", "M04_Vegetation", "M05_Concrete"}
PHYSICS_METHODS = {"M06_Collision", "M07_Density", "M08_Friction",
                   "M09_Stress", "M10_Temperature", "M11_Restitution"}


# ── Data models ───────────────────────────────────────────────────────────────
@dataclass
class RunRecord:
    run_id: str
    timestamp: str
    results: list[dict[str, Any]]
    adequacy_score: float
    visual_score: float
    physics_score: float
    elapsed_s: float


@dataclass
class MetricsCollector:
    """
    Accumulates run records and computes adequacy scores.

    Can be used standalone or as an Observer subscriber to EventBus.
    """

    history_path: Path = Path("data/processed/metrics_history.jsonl")
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _history: list[RunRecord] = field(default_factory=list, repr=False)

    # ── scoring ───────────────────────────────────────────────────────────────
    @staticmethod
    def score_result(result: dict[str, Any]) -> float:
        """
        Compute the score for a single method result dict.

        A PASS earns the full ``METHOD_MAX_SCORES`` allocation.
        A FAIL earns 0 (or partial credit for numeric delta, M11 only).
        """
        method_key = result.get("method", "")
        max_score = METHOD_MAX_SCORES.get(method_key, 0.0)

        if result.get("status") == "PASS":
            return max_score

        # M11: partial credit proportional to closeness of bounce
        if method_key == "M11_Restitution":
            measured = float(result.get("measured_bounce_m", 0))
            expected = float(result.get("analytical_bounce_m", 1e-6))
            delta    = abs(measured - expected)
            ratio    = max(0.0, 1.0 - delta / (expected + 1e-9))
            return round(max_score * ratio, 2)

        return 0.0

    def compute_adequacy(
        self, results: list[dict[str, Any]]
    ) -> dict[str, float]:
        """
        Compute visual, physics, and overall adequacy scores from *results*.
        """
        v_score = p_score = 0.0
        v_max = sum(v for k, v in METHOD_MAX_SCORES.items() if k in VISUAL_METHODS)
        p_max = sum(v for k, v in METHOD_MAX_SCORES.items() if k in PHYSICS_METHODS)

        for r in results:
            key = r.get("method", "")
            pts = self.score_result(r)
            if key in VISUAL_METHODS:
                v_score += pts
            elif key in PHYSICS_METHODS:
                p_score += pts

        overall = (v_score + p_score) / (v_max + p_max) * 100
        return {
            "visual_score_pct":   round(v_score / v_max * 100, 1) if v_max else 0.0,
            "physics_score_pct":  round(p_score / p_max * 100, 1) if p_max else 0.0,
            "overall_score_pct":  round(overall, 1),
            "visual_pts":         v_score,
            "physics_pts":        p_score,
            "max_visual_pts":     v_max,
            "max_physics_pts":    p_max,
        }

    # ── recording ─────────────────────────────────────────────────────────────
    def record_run(
        self,
        results: list[dict[str, Any]],
        elapsed_s: float = 0.0,
        run_id: str | None = None,
    ) -> RunRecord:
        """Persist a validation run to history and return the RunRecord."""
        scores = self.compute_adequacy(results)
        ts = datetime.now(timezone.utc).isoformat()
        rid = run_id or ts.replace(":", "-").replace("+", "Z")

        record = RunRecord(
            run_id=rid,
            timestamp=ts,
            results=results,
            adequacy_score=scores["overall_score_pct"],
            visual_score=scores["visual_score_pct"],
            physics_score=scores["physics_score_pct"],
            elapsed_s=elapsed_s,
        )

        with self._lock:
            self._history.append(record)
            self._append_jsonl(record)

        return record

    def _append_jsonl(self, record: RunRecord) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({
            "run_id": record.run_id,
            "timestamp": record.timestamp,
            "adequacy_score": record.adequacy_score,
            "visual_score": record.visual_score,
            "physics_score": record.physics_score,
            "elapsed_s": record.elapsed_s,
            "n_results": len(record.results),
        })
        with self.history_path.open("a") as fh:
            fh.write(line + "\n")

    # ── reporting ─────────────────────────────────────────────────────────────
    def print_adequacy_table(self, results: list[dict[str, Any]]) -> None:
        """Pretty-print the adequacy matrix to the terminal."""
        scores = self.compute_adequacy(results)

        table = Table(
            title="[bold cyan]DTVF Adequacy Matrix",
            show_lines=True,
        )
        table.add_column("Method", style="cyan", min_width=20)
        table.add_column("Category", style="magenta")
        table.add_column("Score", justify="right")
        table.add_column("Max", justify="right")
        table.add_column("Status")

        for r in results:
            key = r.get("method", "?")
            pts = self.score_result(r)
            mx  = METHOD_MAX_SCORES.get(key, 0.0)
            cat = "Visual" if key in VISUAL_METHODS else "Physics"
            status = r.get("status", "?")
            colour = "green" if status == "PASS" else "red"
            table.add_row(
                key, cat,
                f"{pts:.1f}", f"{mx:.1f}",
                f"[{colour}]{status}[/{colour}]",
            )

        console.print(table)
        console.print()
        console.print(
            f"  [bold]Visual  adequacy:[/] [cyan]{scores['visual_score_pct']}%[/]  "
            f"({scores['visual_pts']:.0f} / {scores['max_visual_pts']:.0f} pts)"
        )
        console.print(
            f"  [bold]Physics adequacy:[/] [cyan]{scores['physics_score_pct']}%[/]  "
            f"({scores['physics_pts']:.0f} / {scores['max_physics_pts']:.0f} pts)"
        )
        colour = "green" if scores["overall_score_pct"] >= 80 else "yellow"
        console.print(
            f"  [bold]Overall adequacy:[/] [{colour}]{scores['overall_score_pct']}%[/{colour}]"
        )

    def load_history(self) -> list[dict[str, Any]]:
        """Return all persisted run records from the JSONL file."""
        if not self.history_path.exists():
            return []
        records = []
        for line in self.history_path.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
        return records

    def trend_summary(self) -> None:
        """Print adequacy score trend across all historical runs."""
        history = self.load_history()
        if not history:
            console.print("[yellow]No historical runs found.")
            return

        t = Table(title="Adequacy Score Trend")
        t.add_column("Run ID", style="cyan")
        t.add_column("Timestamp", style="dim")
        t.add_column("Overall %", justify="right")
        t.add_column("Visual %", justify="right")
        t.add_column("Physics %", justify="right")

        for rec in history[-10:]:  # last 10 runs
            score = rec.get("adequacy_score", 0.0)
            colour = "green" if score >= 80 else "yellow" if score >= 50 else "red"
            t.add_row(
                rec.get("run_id", "?")[:16],
                rec.get("timestamp", "")[:16],
                f"[{colour}]{score}[/{colour}]",
                str(rec.get("visual_score", "?")),
                str(rec.get("physics_score", "?")),
            )
        console.print(t)
