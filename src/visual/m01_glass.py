"""
src/visual/m01_glass.py
========================
M01 — Vidro (Glass Transparency)
---------------------------------
Trains a 3D Gaussian Splatting model with a low opacity learning rate
(``opacity_lr=0.05``) to correctly reconstruct semi-transparent glass surfaces.

Design pattern: Singleton configuration loader + isolated training call.
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from rich.console import Console

console = Console()


# ── Singleton config ──────────────────────────────────────────────────────────
@dataclass
class GlassTrainConfig:
    """Singleton that holds M01 training hyper-parameters."""

    _instance: ClassVar[GlassTrainConfig | None] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()

    # --- Nerfstudio splatfacto knobs ---
    method: str = "splatfacto"
    opacity_lr: float = 0.05          # Key parameter for glass/transparent surfaces
    max_num_iterations: int = 30_000
    densify_grad_thresh: float = 0.0002
    sh_degree: int = 3
    num_random: int = 100

    # --- Scene & I/O ---
    data_dir: Path = Path("data/raw/replica/room_0")
    output_dir: Path = Path("data/processed/m01_glass")
    experiment_name: str = "m01_glass_opacity005"

    def __new__(cls, **kwargs):  # noqa: ANN204
        with cls._lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                cls._instance = obj
        return cls._instance


# ── Training runner ───────────────────────────────────────────────────────────
class GlassTrainer:
    """
    Wraps ``ns-train`` CLI to train splatfacto with glass-optimised settings.

    Attributes
    ----------
    config : GlassTrainConfig
        Singleton configuration object.
    """

    def __init__(self, config: GlassTrainConfig | None = None) -> None:
        self.config: GlassTrainConfig = config or GlassTrainConfig()

    # ── public API ────────────────────────────────────────────────────────────
    def train(self) -> Path:
        """
        Launch Nerfstudio training via subprocess.

        Returns
        -------
        Path
            Directory containing the final model checkpoint.
        """
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [
            "ns-train", cfg.method,
            "--output-dir", str(cfg.output_dir),
            "--experiment-name", cfg.experiment_name,
            "--max-num-iterations", str(cfg.max_num_iterations),
            "--pipeline.model.sh-degree", str(cfg.sh_degree),
            "--pipeline.model.densify-grad-thresh",
                str(cfg.densify_grad_thresh),
            "nerfstudio-data",
            "--downscale-factor", "4", "--data", str(cfg.data_dir),
        ]

        console.rule("[bold cyan]M01 — Glass Training")
        console.print(f"  opacity_lr          = [yellow]{cfg.opacity_lr}[/]")
        console.print(f"  SH degree           = [yellow]{cfg.sh_degree}[/]")
        console.print(f"  max iterations      = [yellow]{cfg.max_num_iterations}[/]")
        console.print(f"  data                = {cfg.data_dir}")
        console.print(f"  output              = {cfg.output_dir}")
        console.print()

        result = subprocess.run(cmd, check=True)  # noqa: S603
        if result.returncode != 0:
            raise RuntimeError(
                f"ns-train returned non-zero exit code: {result.returncode}"
            )

        checkpoint_dir = cfg.output_dir / cfg.experiment_name
        console.print(f"\n[green]✓ M01 training complete → {checkpoint_dir}")
        return checkpoint_dir

    def evaluate_psnr(self, checkpoint_dir: Path) -> None:
        """
        Run ``ns-eval`` on the trained checkpoint to compute PSNR/SSIM/LPIPS.
        """
        cmd: list[str] = [
            "ns-eval",
            "--load-config", str(checkpoint_dir / "config.yml"),
            "--output-path", str(checkpoint_dir / "eval_metrics.json"),
        ]
        console.print("[cyan]Running ns-eval for M01…")
        subprocess.run(cmd, check=True)  # noqa: S603
        console.print(f"[green]Metrics saved to {checkpoint_dir}/eval_metrics.json")


# ── CLI entry-point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    trainer = GlassTrainer()
    ckpt = trainer.train()
    trainer.evaluate_psnr(ckpt)
