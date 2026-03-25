#!/usr/bin/env python3
"""
download_replica.py
====================
Downloads and prepares the Replica Dataset ``room_0`` scene for Nerfstudio.

Usage
-----
    python scripts/download_replica.py \
        --output_dir data/raw/replica \
        --scene room_0

Output
------
    data/raw/replica/room_0/
        images/              ← RGB frames (PNG)
        depth/               ← depth maps (optional)
        transforms.json      ← Nerfstudio-compatible camera file
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

console = Console()

# ── Replica public mirror ─────────────────────────────────────────────────────
# Official source: https://github.com/facebookresearch/Replica-Dataset
# Lightweight sequences: https://github.com/facebookresearch/nerfstudio (replica loader)
REPLICA_BASE_URL = (
    "https://raw.githubusercontent.com/facebookresearch/nerfstudio/"
    "main/scripts/downloads/replica_download_links.json"
)

# Nerfstudio ships a convenience downloader; we replicate its logic here
# so the framework has no external CLI dependency.
NERFSTUDIO_REPLICA_URLS: dict[str, str] = {
    "room_0": (
        "https://huggingface.co/datasets/nerfstudio/nerfstudio-data/resolve/main/"
        "replica_room0.zip"
    ),
    # Add more scenes here as needed
}


# ── Progress-aware download ───────────────────────────────────────────────────
def _download_with_progress(url: str, dest: Path) -> None:
    """Stream a file from *url* to *dest* with a Rich progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    with Progress(
        TextColumn("[bold blue]{task.fields[filename]}", justify="right"),
        BarColumn(bar_width=None),
        TaskProgressColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        req = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}))  # noqa: S310
        total = int(req.headers.get("Content-Length", 0))
        task = progress.add_task(
            "download", filename=dest.name, total=total or None
        )
        with dest.open("wb") as fh:
            while chunk := req.read(1 << 16):
                fh.write(chunk)
                progress.update(task, advance=len(chunk))


# ── Nerfstudio transforms.json builder ───────────────────────────────────────
def _build_transforms(
    images_dir: Path,
    traj_file: Path,
    width: int = 1200,
    height: int = 680,
    fl_x: float = 600.0,
    fl_y: float = 600.0,
    cx: float = 599.5,
    cy: float = 339.5,
) -> dict[str, Any]:
    """
    Construct a Nerfstudio ``transforms.json`` from Replica's ground-truth
    trajectory file (``traj.txt`` — 4×4 row-major matrices, one per line group).

    Intrinsics are fixed for Replica RGB sensor (1200×680).
    """
    frames: list[dict[str, Any]] = []

    image_paths = sorted(images_dir.glob("frame*.jpg")) + sorted(
        images_dir.glob("frame*.png")
    )

    if traj_file.exists():
        raw = traj_file.read_text().strip().split("\n")
        matrices: list[np.ndarray] = []
        buf: list[str] = []
        for line in raw:
            line = line.strip()
            if not line:
                continue
            buf.append(line)
            if len(buf) == 4:
                mat = np.array(
                    [[float(v) for v in row.split()] for row in buf],
                    dtype=np.float64,
                )
                matrices.append(mat)
                buf = []
    else:
        console.print("[yellow]traj.txt not found — using identity poses (stub).")
        matrices = [np.eye(4) for _ in image_paths]

    for img_path, c2w in zip(image_paths, matrices):
        # Convert Replica OpenCV → NeRF (flip Y and Z axes)
        c2w[0:3, 1] *= -1
        c2w[0:3, 2] *= -1
        frames.append(
            {
                "file_path": f"images/{img_path.name}",
                "transform_matrix": c2w.tolist(),
            }
        )

    return {
        "camera_model": "OPENCV",
        "fl_x": fl_x,
        "fl_y": fl_y,
        "cx": cx,
        "cy": cy,
        "w": width,
        "h": height,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "frames": frames,
    }


# ── Main orchestration ────────────────────────────────────────────────────────
def download_replica(scene: str, output_dir: Path) -> Path:
    """Download, extract and prepare Replica *scene* under *output_dir*."""
    scene_dir = output_dir / scene
    scene_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / f"{scene}.zip"

    if scene not in NERFSTUDIO_REPLICA_URLS:
        console.print(
            f"[red]Scene '{scene}' not in known URL map. "
            f"Available: {list(NERFSTUDIO_REPLICA_URLS)}"
        )
        sys.exit(1)

    url = NERFSTUDIO_REPLICA_URLS[scene]

    # ── Download ──────────────────────────────────────────────────────────────
    if not zip_path.exists():
        console.print(f"[cyan]Downloading {scene} from {url}…")
        _download_with_progress(url, zip_path)
    else:
        console.print(f"[green]Archive already present: {zip_path}")

    # ── Extract ───────────────────────────────────────────────────────────────
    images_dir = scene_dir / "images"
    if not images_dir.exists() or not any(images_dir.iterdir()):
        console.print("[cyan]Extracting archive…")
        shutil.unpack_archive(str(zip_path), str(scene_dir))
        # Flatten nested dirs if present
        subdirs = [d for d in scene_dir.iterdir() if d.is_dir()]
        if len(subdirs) == 1 and subdirs[0] != images_dir:
            for item in subdirs[0].iterdir():
                shutil.move(str(item), str(scene_dir))
            subdirs[0].rmdir()
        console.print("[green]Extraction complete.")
    else:
        console.print("[green]Images already extracted.")

    # ── Build transforms.json ─────────────────────────────────────────────────
    transforms_path = scene_dir / "transforms.json"
    if not transforms_path.exists():
        console.print("[cyan]Building transforms.json…")
        traj_file = scene_dir / "traj.txt"
        transforms = _build_transforms(scene_dir / "images", traj_file)
        transforms_path.write_text(json.dumps(transforms, indent=2))
        console.print(
            f"[green]transforms.json written with "
            f"{len(transforms['frames'])} frames."
        )
    else:
        console.print("[green]transforms.json already exists.")

    console.print(f"\n[bold green]✓ Dataset ready at {scene_dir}")
    return scene_dir


# ── CLI ───────────────────────────────────────────────────────────────────────
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare Replica Dataset for Nerfstudio."
    )
    parser.add_argument(
        "--scene",
        default="room_0",
        choices=list(NERFSTUDIO_REPLICA_URLS),
        help="Replica scene name (default: room_0)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/raw/replica"),
        help="Root directory for raw data (default: data/raw/replica)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    download_replica(scene=args.scene, output_dir=args.output_dir)
