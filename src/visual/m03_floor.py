"""
src/visual/m03_floor.py
========================
M03 — Piso (Floor Specular Reflections)
-----------------------------------------
Applies a post-process specular shader over the rendered Gaussian splatting
output to simulate wet/rough floor reflections.

The shader is implemented as a NumPy/Pillow raster pass that:
  1. Estimates surface normals from a depth map (finite-difference).
  2. Computes a Blinn-Phong specular term per pixel.
  3. Composites the result onto the RGB render.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from dataclasses import dataclass
from PIL import Image
from rich.console import Console

console = Console()


@dataclass
class FloorShaderConfig:
    specular_exponent: float = 32.0   # Phong shininess; lower = rougher
    wetness_factor: float = 0.45      # [0,1] blend weight for wet-floor effect
    light_direction: tuple[float, float, float] = (0.0, 1.0, 0.5)
    output_dir: Path = Path("data/processed/m03_floor")


class FloorSpecularShader:
    """
    CPU-based specular shader pass applied to pre-rendered images + depth maps.

    Observer Pattern: results are emitted to registered listeners.
    """

    def __init__(self, config: FloorShaderConfig | None = None) -> None:
        self.config = config or FloorShaderConfig()
        self._listeners: list = []

    def subscribe(self, fn) -> None:  # noqa: ANN001
        """Register a callable that receives (rgb_out: np.ndarray) on completion."""
        self._listeners.append(fn)

    def _notify(self, result: np.ndarray) -> None:
        for fn in self._listeners:
            fn(result)

    # ── core algorithm ────────────────────────────────────────────────────────
    @staticmethod
    def _estimate_normals(depth: np.ndarray) -> np.ndarray:
        """
        Estimate surface normals from a depth map via finite-difference gradients.

        Returns (H, W, 3) unit-normal array.
        """
        dzdx = np.gradient(depth, axis=1)
        dzdy = np.gradient(depth, axis=0)
        normals = np.stack([-dzdx, -dzdy, np.ones_like(depth)], axis=-1)
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        return normals / (norm + 1e-8)

    def apply(self, rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        Apply specular shader to *rgb* image using *depth* for normal estimation.

        Parameters
        ----------
        rgb   : (H, W, 3) float32 in [0, 1]
        depth : (H, W)    float32, metric depth

        Returns
        -------
        np.ndarray  (H, W, 3) float32 composited image.
        """
        cfg = self.config
        normals = self._estimate_normals(depth)

        # Normalise light direction
        L = np.array(cfg.light_direction, dtype=np.float32)
        L /= np.linalg.norm(L)

        # View direction (assume orthographic: straight down +Z)
        V = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Half-vector (Blinn-Phong)
        H = (L + V) / np.linalg.norm(L + V)

        # Specular term per pixel: (N·H)^shininess
        NdotH = np.clip(np.einsum("hwc,c->hw", normals, H), 0.0, 1.0)
        specular = NdotH ** cfg.specular_exponent

        # Composite
        specular_rgb = specular[:, :, np.newaxis] * np.ones(3)
        out = np.clip(
            rgb + cfg.wetness_factor * specular_rgb, 0.0, 1.0
        ).astype(np.float32)

        self._notify(out)
        return out

    def process_directory(self, rgb_dir: Path, depth_dir: Path) -> None:
        """
        Batch-process all matching RGB/depth pairs in given directories.
        Saves composited images to ``config.output_dir``.
        """
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        rgb_files = sorted(rgb_dir.glob("*.png")) + sorted(rgb_dir.glob("*.jpg"))
        console.rule("[bold cyan]M03 — Floor Specular Shader")

        for rgb_path in rgb_files:
            depth_path = depth_dir / (rgb_path.stem + ".npy")
            if not depth_path.exists():
                console.print(f"[yellow]Skipping {rgb_path.name}: no depth map")
                continue

            rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
            depth = np.load(depth_path).astype(np.float32)

            result = self.apply(rgb, depth)

            out_path = cfg.output_dir / rgb_path.name
            Image.fromarray((result * 255).astype(np.uint8)).save(out_path)
            console.print(f"  [green]✓[/] {out_path.name}")

        console.print(f"\n[green]M03 complete → {cfg.output_dir}")


if __name__ == "__main__":
    shader = FloorSpecularShader()
    shader.process_directory(
        rgb_dir=Path("data/raw/replica/room_0/images"),
        depth_dir=Path("data/raw/replica/room_0/depth"),
    )
