#!/usr/bin/env python3
"""
scripts/trigger_interaction.py
================================
CLI tool to trigger interactions on the Digital Twin via TwinBridge.

Examples
--------
    # Move chair_01 by +0.1 m on X axis:
    python scripts/trigger_interaction.py --move chair_01 --offset 0.1,0,0

    # Query current state of chair_01:
    python scripts/trigger_interaction.py --query chair_01

    # List all registered objects:
    python scripts/trigger_interaction.py --list

    # Step the physics simulation N times:
    python scripts/trigger_interaction.py --step 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table

from src.sync.twin_bridge import (
    EventBus,
    IDMapper,
    InMemoryTransformBackend,
    ObjectMapping,
    PhysicsClient,
    SyncEvent,
    TwinBridge,
)

console = Console()


# ── helpers ───────────────────────────────────────────────────────────────────
def _parse_offset(raw: str) -> tuple[float, float, float]:
    """Parse '0.1,0,0' → (0.1, 0.0, 0.0)."""
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--offset requires exactly 3 comma-separated floats, got: {raw}")
    return (parts[0], parts[1], parts[2])


def _default_bridge(physics_host: str, physics_port: int) -> TwinBridge:
    """
    Build a TwinBridge with default demo mappings.
    In production, mappings are loaded from configs/id_map.json.
    """
    bridge = TwinBridge.get_instance(
        physics_host=physics_host,
        physics_port=physics_port,
        visual_backend=InMemoryTransformBackend(),
    )

    # Load ID mappings from config if available
    config_path = Path("configs/id_map.json")
    if config_path.exists():
        mappings = json.loads(config_path.read_text())
        for m in mappings:
            bridge.register_object(
                ObjectMapping(
                    object_id=m["object_id"],
                    physics_body_id=m["physics_body_id"],
                    sensor_ids=m.get("sensor_ids", []),
                    description=m.get("description", ""),
                )
            )
    else:
        # Demo defaults
        bridge.register_object(ObjectMapping("chair_01", physics_body_id=1))
        bridge.register_object(ObjectMapping("table_01", physics_body_id=2))
        bridge.register_object(ObjectMapping("door_01",  physics_body_id=3))

    return bridge


# ── command handlers ──────────────────────────────────────────────────────────
def cmd_move(bridge: TwinBridge, object_id: str, offset: tuple[float, float, float]) -> None:
    success = bridge.move_object(object_id, offset)
    if not success:
        sys.exit(1)


def cmd_query(bridge: TwinBridge, object_id: str) -> None:
    mapping = bridge.id_mapper.get_by_name(object_id)
    if mapping is None:
        console.print(f"[red]Object '{object_id}' not found in ID map.")
        sys.exit(1)
    try:
        state = bridge._physics.get_state(mapping.physics_body_id)
        console.print(json.dumps(state, indent=2))
    except ConnectionError as exc:
        console.print(f"[red]Physics server unreachable: {exc}")
        sys.exit(1)


def cmd_list(bridge: TwinBridge) -> None:
    table = Table(title="Registered Objects")
    table.add_column("Object ID", style="cyan")
    table.add_column("Body ID", style="magenta")
    table.add_column("Sensor IDs")
    table.add_column("Description")
    for m in bridge.id_mapper.all_mappings():
        table.add_row(
            m.object_id,
            str(m.physics_body_id),
            ", ".join(m.sensor_ids) or "—",
            m.description or "—",
        )
    console.print(table)


def cmd_step(bridge: TwinBridge, steps: int) -> None:
    for i in range(steps):
        try:
            bridge._physics.step()
        except ConnectionError as exc:
            console.print(f"[red]Step {i} failed: {exc}")
            sys.exit(1)
    console.print(f"[green]Stepped simulation {steps} time(s).")


# ── CLI parser ────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DTVF Interaction Trigger — command the Digital Twin.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--physics-host", default="localhost",
        help="PhysicsServer host (default: localhost)"
    )
    p.add_argument(
        "--physics-port", type=int, default=6006,
        help="PhysicsServer port (default: 6006)"
    )

    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--move", metavar="OBJECT_ID",
        help="Object to move (e.g. chair_01)"
    )
    group.add_argument(
        "--query", metavar="OBJECT_ID",
        help="Print current physics state of an object"
    )
    group.add_argument(
        "--list", action="store_true",
        help="List all registered objects"
    )
    group.add_argument(
        "--step", type=int, metavar="N",
        help="Step the simulation N times"
    )

    p.add_argument(
        "--offset", metavar="dx,dy,dz",
        help="World-space offset for --move (e.g. 0.1,0,0)"
    )
    return p


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    bridge = _default_bridge(args.physics_host, args.physics_port)

    # Subscribe a logger for demo purposes
    def _log_event(event: SyncEvent, payload: dict) -> None:
        if event == SyncEvent.INTERACTION_TRIGGER:
            console.print(
                f"[bold green][EVENT] {event.name}: {json.dumps(payload)}"
            )

    bridge.event_bus.subscribe(SyncEvent.INTERACTION_TRIGGER, _log_event)

    if args.move:
        if not args.offset:
            parser.error("--move requires --offset dx,dy,dz")
        offset = _parse_offset(args.offset)
        cmd_move(bridge, args.move, offset)

    elif args.query:
        cmd_query(bridge, args.query)

    elif args.list:
        cmd_list(bridge)

    elif args.step is not None:
        cmd_step(bridge, args.step)


if __name__ == "__main__":
    main()
