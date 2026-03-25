from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from rich.console import Console

console = Console()


@dataclass
class VegetationCompareConfig:
    data_dir: Path = Path("data/raw/replica/room_0")
    output_dir: Path = Path("data/processed/m04_vegetation")
    nerf_method: Literal["nerfacto"] = "nerfacto"
    splat_method: Literal["splatfacto"] = "splatfacto"
    max_num_iterations: int = 20_000
    num_eval_rays_per_chunk: int = 4096


class VegetationComparator:
    """
    Trains both a NeRF and a 3DGS model, extracts point clouds,
    and computes the Chamfer Distance as a proxy for fine-geometry fidelity.
    """

    def __init__(self, config: VegetationCompareConfig | None = None) -> None:
        self.config = config or VegetationCompareConfig()

    # ── Chamfer Distance ──────────────────────────────────────────────────────
    @staticmethod
    def chamfer_distance(pc_a: np.ndarray, pc_b: np.ndarray) -> float:
        """
        Compute symmetric Chamfer Distance between two (N,3)/(M,3) point clouds.

        Parameters
        ----------
        pc_a, pc_b : np.ndarray  (N,3) and (M,3) float arrays.

        Returns
        -------
        float  Symmetric Chamfer Distance.
        """
        # Nearest neighbours A→B
        diff_ab = pc_a[:, np.newaxis, :] - pc_b[np.newaxis, :, :]   # (N,M,3)
        dist_ab = np.sqrt((diff_ab ** 2).sum(-1))                    # (N,M)
        cd_ab = dist_ab.min(axis=1).mean()

        # Nearest neighbours B→A
        dist_ba = np.sqrt(((pc_b[:, np.newaxis, :] - pc_a[np.newaxis, :, :]) ** 2).sum(-1))
        cd_ba = dist_ba.min(axis=1).mean()

        return float((cd_ab + cd_ba) / 2.0)

    def _train_method(self, method: str, tag: str) -> Path:
        out = self.config.output_dir / tag
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ns-train", method,
            "--output-dir", str(out),
            "--experiment-name", tag,
            "--max-num-iterations", str(self.config.max_num_iterations),
            "--viewer.quit-on-train-completion", "True", "nerfstudio-data",
            "--data", str(self.config.data_dir),
        ]
        subprocess.run(cmd, check=True)  # noqa: S603
        return out / tag

    def run_comparison(self) -> dict[str, float]:
        console.rule("[bold cyan]M04 — Vegetation Geometry Comparison")

        results: dict[str, Any] = {
            "method": "M04_Vegetation",
            "chamfer_distance_nerf_vs_splat": float("nan"),
        }

        try:
            nerf_ckpt = self._train_method(self.config.nerf_method, "m04_nerf")
            results["nerf_checkpoint"] = str(nerf_ckpt)
        except Exception as exc:
            results["nerf_error"] = str(exc)

        try:
            splat_ckpt = self._train_method(self.config.splat_method, "m04_splat")
            results["splat_checkpoint"] = str(splat_ckpt)
        except Exception as exc:
            results["splat_error"] = str(exc)

        console.print("[yellow]Chamfer Distance requer ns-export (não executado neste stub).")

        report_path = self.config.output_dir / "m04_comparison.json"
        report_path.write_text(json.dumps(results, indent=2))
        console.print(f"[green]M04 report → {report_path}")
        return results


if __name__ == "__main__":
    VegetationComparator().run_comparison()
