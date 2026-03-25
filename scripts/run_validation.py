from __future__ import annotations
from src.reporting.profiler import ComputationalProfiler

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table

console = Console()

# ── lazy imports (avoid GPU init at import time) ──────────────────────────────
def _run_visual_methods(selected: set[str]) -> list[dict]:
    from src.visual.m01_glass import GlassTrainer
    from src.visual.m02_metal import MetalRenderer
    from src.visual.m03_floor import FloorSpecularShader
    from src.visual.m04_vegetation import VegetationComparator
    from src.visual.m05_concrete import ConcreteInspector

    results = []

    if "M01" in selected:
        console.rule("[bold cyan]M01 — Glass")
        with ComputationalProfiler("M01_Glass") as prof:
            try:
                trainer = GlassTrainer()
                ckpt = trainer.train()
                r = {"method": "M01_Glass", "checkpoint": str(ckpt), "status": "PASS"}
            except Exception as exc:
                r = {"method": "M01_Glass", "error": str(exc), "status": "FAIL"}
        prof.finalize(r["status"])
        r["computational_cost"] = prof.cost.to_dict()
        results.append(r)

    if "M02" in selected:
        console.rule("[bold cyan]M02 — Metal")
        with ComputationalProfiler("M02_Metal") as prof:
            try:
                MetalRenderer().launch_training()
                r = {"method": "M02_Metal", "sh_degree": 3, "status": "PASS"}
            except Exception as exc:
                r = {"method": "M02_Metal", "error": str(exc), "status": "FAIL"}
        prof.finalize(r["status"])
        r["computational_cost"] = prof.cost.to_dict()
        results.append(r)

    if "M03" in selected:
        console.rule("[bold cyan]M03 — Floor")
        with ComputationalProfiler("M03_Floor") as prof:
            try:
                shader = FloorSpecularShader()
                shader.process_directory(
                    rgb_dir=Path("data/raw/replica/room_0/images"),
                    depth_dir=Path("data/raw/replica/room_0/depth"),
                )
                r = {"method": "M03_Floor", "status": "PASS"}
            except Exception as exc:
                r = {"method": "M03_Floor", "error": str(exc), "status": "FAIL"}
        prof.finalize(r["status"])
        r["computational_cost"] = prof.cost.to_dict()
        results.append(r)

    if "M04" in selected:
        console.rule("[bold cyan]M04 — Vegetation")
        with ComputationalProfiler("M04_Vegetation") as prof:
            try:
                r = VegetationComparator().run_comparison()
                r["status"] = "PASS"
            except Exception as exc:
                r = {"method": "M04_Vegetation", "error": str(exc), "status": "FAIL"}
        prof.finalize(r["status"])
        r["computational_cost"] = prof.cost.to_dict()
        results.append(r)

    if "M05" in selected:
        console.rule("[bold cyan]M05 — Concrete")
        with ComputationalProfiler("M05_Concrete") as prof:
            try:
                ConcreteInspector().inspect_directory()
                r = {"method": "M05_Concrete", "status": "PASS"}
            except Exception as exc:
                r = {"method": "M05_Concrete", "error": str(exc), "status": "FAIL"}
        prof.finalize(r["status"])
        r["computational_cost"] = prof.cost.to_dict()
        results.append(r)
    return results


def _run_physics_methods(selected: set[str]) -> list[dict]:
    from src.physics.physics_methods import PHYSICS_METHODS

    results = []
    for key, cls in PHYSICS_METHODS.items():
        if key not in selected:
            continue
        console.rule(f"[bold magenta]{key} — {cls.__name__}")
        with ComputationalProfiler(key) as prof:
            try:
                method = cls()
                r = method.validate()
            except Exception as exc:
                r = {"method": key, "error": str(exc), "status": "FAIL"}
        prof.finalize(r["status"])
        r["computational_cost"] = prof.cost.to_dict()
        results.append(r)
    return results


# ── reporting ─────────────────────────────────────────────────────────────────
def _print_summary(results: list[dict]) -> None:
    table = Table(title="DTVF Validation Summary", show_lines=True)
    table.add_column("Method", style="bold cyan", min_width=20)
    table.add_column("Status", min_width=8)
    table.add_column("Details")

    for r in results:
        status = r.get("status", "—")
        colour = "green" if status == "PASS" else "red"
        details = {k: v for k, v in r.items() if k not in ("method", "status")}
        table.add_row(
            r.get("method", "?"),
            f"[{colour}]{status}[/{colour}]",
            json.dumps(details, indent=None)[:80],
        )

    console.print(table)
    passed = sum(1 for r in results if r.get("status") == "PASS")
    console.print(
        f"\n[bold]Results: {passed}/{len(results)} PASS "
        f"({'[green]ALL PASS' if passed == len(results) else '[red]SOME FAIL'})[/bold]"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────
ALL_METHODS = {"M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "M10", "M11"}
VISUAL_METHODS = {"M01", "M02", "M03", "M04", "M05"}
PHYSICS_METHODS_KEYS = {"M06", "M07", "M08", "M09", "M10", "M11"}


def main() -> None:
    parser = argparse.ArgumentParser(description="DTVF Master Validation Runner")
    parser.add_argument(
        "--methods", nargs="+", metavar="MXX",
        help="Specific methods to run (e.g. M06 M11). Default: all."
    )
    parser.add_argument(
        "--skip-visual", action="store_true",
        help="Skip training-heavy visual methods M01–M05."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/validation_report.json"),
        help="Output report path."
    )
    args = parser.parse_args()

    selected: set[str] = (
        set(args.methods) if args.methods else ALL_METHODS
    )
    if args.skip_visual:
        selected -= VISUAL_METHODS

    unknown = selected - ALL_METHODS
    if unknown:
        console.print(f"[red]Unknown methods: {unknown}. Valid: {sorted(ALL_METHODS)}")
        sys.exit(1)

    console.rule("[bold white]DTVF — Digital Twin Validation Framework")
    console.print(f"Running methods: [yellow]{sorted(selected)}")
    t0 = time.monotonic()

    results: list[dict] = []

    visual_sel = selected & VISUAL_METHODS
    if visual_sel:
        results.extend(_run_visual_methods(visual_sel))

    phys_sel = selected & PHYSICS_METHODS_KEYS
    if phys_sel:
        results.extend(_run_physics_methods(phys_sel))

    elapsed = time.monotonic() - t0
    console.print(f"\n[dim]Total elapsed: {elapsed:.1f}s")

    # Save report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    console.print(f"[green]Report saved → {args.output}")

    _print_summary(results)

    # Exit code reflects pass/fail
    sys.exit(0 if all(r.get("status") == "PASS" for r in results) else 1)


if __name__ == "__main__":
    main()
