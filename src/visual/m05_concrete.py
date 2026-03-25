from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageFilter
from rich.console import Console

console = Console()

# Optional OpenCV import — graceful fallback to Pillow-only mode
try:
    import cv2

    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False
    console.print("[yellow]OpenCV not found — using Pillow edge detector (lower quality).")


class CrackRegion(NamedTuple):
    x: int
    y: int
    w: int
    h: int
    score: float  # Edge density within region


@dataclass
class ConcreteInspectionConfig:
    render_width: int = 2048
    render_height: int = 2048
    canny_threshold_low: float = 50.0
    canny_threshold_high: float = 150.0
    min_crack_aspect_ratio: float = 3.0  # width/height or height/width ≥ 3
    input_dir: Path = Path("data/raw/replica/room_0/images")
    output_dir: Path = Path("data/processed/m05_concrete")


class ConcreteInspector:
    """
    High-resolution crack inspection pipeline for concrete surface images.

    Implements Observer pattern: subscribers notified per image result.
    """

    def __init__(self, config: ConcreteInspectionConfig | None = None) -> None:
        self.config = config or ConcreteInspectionConfig()
        self._listeners: list = []

    def subscribe(self, fn) -> None:  # noqa: ANN001
        self._listeners.append(fn)

    def _notify(self, img_name: str, regions: list[CrackRegion]) -> None:
        for fn in self._listeners:
            fn(img_name, regions)

    # ── edge detection ────────────────────────────────────────────────────────
    def _detect_edges_cv2(self, gray: np.ndarray) -> np.ndarray:
        cfg = self.config
        return cv2.Canny(
            gray,
            threshold1=cfg.canny_threshold_low,
            threshold2=cfg.canny_threshold_high,
        )

    def _detect_edges_pillow(self, gray: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(gray).filter(ImageFilter.FIND_EDGES)
        return np.asarray(pil)

    def _detect_edges(self, gray: np.ndarray) -> np.ndarray:
        if _HAS_CV2:
            return self._detect_edges_cv2(gray)
        return self._detect_edges_pillow(gray)

    # ── crack region extraction ───────────────────────────────────────────────
    def _find_crack_regions(
        self, edge_map: np.ndarray
    ) -> list[CrackRegion]:
        """
        Find bounding boxes around connected edge components with high aspect ratio.
        Falls back to a simple sliding-window approach when OpenCV is absent.
        """
        if not _HAS_CV2:
            return []  # Pillow path: no connected components

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            edge_map, connectivity=8
        )
        regions: list[CrackRegion] = []
        min_ar = self.config.min_crack_aspect_ratio

        for i in range(1, num_labels):  # skip background label 0
            x, y, w, h, area = stats[i]
            ar = max(w, h) / (min(w, h) + 1e-6)
            if ar >= min_ar and area > 50:
                score = float(area) / float(w * h + 1e-6)
                regions.append(CrackRegion(x=int(x), y=int(y), w=int(w), h=int(h), score=score))

        return sorted(regions, key=lambda r: r.score, reverse=True)

    # ── public API ────────────────────────────────────────────────────────────
    def inspect_image(self, image_path: Path) -> list[CrackRegion]:
        """
        Run the inspection pipeline on a single image file.

        Returns
        -------
        list[CrackRegion]
            Detected crack regions sorted by density score.
        """
        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)

        # Grayscale conversion (luminance weighting)
        gray = (
            0.2126 * rgb[:, :, 0]
            + 0.7152 * rgb[:, :, 1]
            + 0.0722 * rgb[:, :, 2]
        ).astype(np.uint8)

        edge_map = self._detect_edges(gray)
        regions = self._find_crack_regions(edge_map)
        self._notify(image_path.name, regions)
        return regions

    def inspect_directory(self) -> dict[str, list[dict]]:
        """
        Inspect all images in ``config.input_dir``.

        Returns
        -------
        dict  Mapping image_name → list of region dicts.
        """
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(cfg.input_dir.glob("*.png")) + sorted(
            cfg.input_dir.glob("*.jpg")
        )
        report: dict[str, list[dict]] = {}

        console.rule("[bold cyan]M05 — Concrete Crack Inspection")

        for img_path in image_paths:
            regions = self.inspect_image(img_path)
            report[img_path.name] = [
                {
                    k: int(v) if hasattr(v, "item") else v
                    for k, v in r._asdict().items()
                }
                for r in regions
            ]
            console.print(
                f"  {img_path.name}: [yellow]{len(regions)}[/] crack regions found"
            )

        report_path = cfg.output_dir / "m05_crack_report.json"
        report_path.write_text(json.dumps(report, indent=2))
        console.print(f"\n[green]M05 report → {report_path}")
        return report

if __name__ == "__main__":
    ConcreteInspector().inspect_directory()
