"""
src/visual/m02_metal.py
========================
M02 — Metal (View-Dependent Reflectance)
-----------------------------------------
Configures a 3DGS render pass with Spherical Harmonics Degree 3 to capture
high-frequency view-dependent effects (metallic specular highlights).

SH degree 3 → 16 coefficients per colour channel → 48 per Gaussian.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

console = Console()


@dataclass
class MetalRenderConfig:
    """
    Rendering configuration for metallic surfaces.

    Parameters
    ----------
    sh_degree : int
        Spherical harmonics degree.  Must be 3 for view-dependent gloss.
    """

    sh_degree: int = 3                # SH degree 3 = view-dependent highlights
    max_num_iterations: int = 30_000
    data_dir: Path = Path("data/raw/replica/room_0")
    output_dir: Path = Path("data/processed/m02_metal")
    experiment_name: str = "m02_metal_sh3"


class MetalRenderer:
    """
    Manages the 3DGS training pipeline optimised for metallic material capture.

    The critical knob is ``sh_degree=3``, which enables view-dependent colour
    variation essential for metallic and glossy materials.
    """

    # SH basis sizes: degree → (degree+1)^2 coefficients
    SH_COEFFICIENTS: dict[int, int] = {0: 1, 1: 4, 2: 9, 3: 16}

    def __init__(self, config: MetalRenderConfig | None = None) -> None:
        self.config: MetalRenderConfig = config or MetalRenderConfig()

    # ── public API ────────────────────────────────────────────────────────────
    def build_nerfstudio_config(self) -> dict[str, Any]:
        """
        Return a dict representing the Nerfstudio YAML override for M02.

        This can be written to a ``.yaml`` file and passed to ``ns-train``
        via ``--config-path``.
        """
        cfg = self.config
        n_coeffs = self.SH_COEFFICIENTS[cfg.sh_degree]

        config_dict: dict[str, Any] = {
            "method_name": "splatfacto",
            "pipeline": {
                "model": {
                    "sh_degree": cfg.sh_degree,
                    # Each Gaussian stores n_coeffs × 3 colour params
                    "sh_num_coefficients": n_coeffs * 3,
                    "max_num_iterations": cfg.max_num_iterations,
                }
            },
        }
        return config_dict

    def save_config(self) -> Path:
        """Serialise the config dict to JSON inside *output_dir*."""
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        dest = cfg.output_dir / "render_config.json"
        dest.write_text(json.dumps(self.build_nerfstudio_config(), indent=2))
        console.print(f"[green]M02 render config saved → {dest}")
        return dest

    def analyse_sh_coefficients(
        self, splat_ckpt_path: Path
    ) -> dict[str, float]:
        """
        Load a saved Gaussian splat checkpoint and compute summary statistics
        on the magnitude of SH coefficients to quantify view-dependency.

        Parameters
        ----------
        splat_ckpt_path : Path
            Path to ``splat.ply`` or ``gaussians.pt`` checkpoint.

        Returns
        -------
        dict
            ``mean_sh_magnitude``, ``max_sh_magnitude``, ``sh_degree``.
        """
        import torch  # noqa: PLC0415 — optional heavy dep

        if splat_ckpt_path.suffix == ".pt":
            state = torch.load(splat_ckpt_path, map_location="cpu")
            # Nerfstudio key convention: "features_rest"
            sh_rest: np.ndarray = (
                state.get("features_rest", torch.zeros(1)).numpy()
            )
        else:
            console.print("[yellow]PLY loader not implemented; returning stubs.")
            sh_rest = np.zeros((1, 15, 3))

        magnitudes = np.linalg.norm(sh_rest, axis=-1)
        return {
            "mean_sh_magnitude": float(magnitudes.mean()),
            "max_sh_magnitude": float(magnitudes.max()),
            "sh_degree": self.config.sh_degree,
        }

    def launch_training(self) -> None:
        """Convenience wrapper: write config then call ns-train subprocess."""
        import subprocess  # noqa: PLC0415

        config_path = self.save_config()
        cfg = self.config

        cmd: list[str] = [
            "ns-train", "splatfacto",
            "--output-dir", str(cfg.output_dir),
            "--experiment-name", cfg.experiment_name,
            "--max-num-iterations", str(cfg.max_num_iterations),
            "--pipeline.model.sh-degree", str(cfg.sh_degree),
            "nerfstudio-data",
            "--downscale-factor", "4", "--data", str(cfg.data_dir),
        ]

        console.rule("[bold cyan]M02 — Metal / SH-3 Training")
        console.print(f"  SH degree           = [yellow]{cfg.sh_degree}[/]")
        console.print(
            f"  SH coefficients/ch  = [yellow]{self.SH_COEFFICIENTS[cfg.sh_degree]}[/]"
        )
        subprocess.run(cmd, check=True)  # noqa: S603


if __name__ == "__main__":
    renderer = MetalRenderer()
    renderer.launch_training()
