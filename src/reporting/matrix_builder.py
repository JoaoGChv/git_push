from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()


# ── Caminhos padrão ───────────────────────────────────────────────────────────
_PROCESSED       = Path("data/processed")
_RAW             = Path("data/raw")
_PROFILER_JSONL  = _PROCESSED / "logs" / "profiler.jsonl"
_REPORT_JSON     = _PROCESSED / "validation_report.json"
_EVAL_OUTPUT     = _PROCESSED / "eval_visual.json"
_PC_OUTPUT_DIR   = _PROCESSED / "pointcloud"
_GT_MESH         = _RAW / "replica" / "room0_mesh.ply"

# ── Modelo de dados ───────────────────────────────────────────────────────────
@dataclass
class VisualMetrics:
    psnr:  float | None = None
    ssim:  float | None = None
    lpips: float | None = None
    source_config: str = ""


@dataclass
class GeometricMetrics:
    chamfer_distance: float | None = None
    num_points_model: int | None = None
    num_points_gt:    int | None = None


@dataclass
class CostMetrics:
    elapsed_s:        float | None = None
    ram_delta_mb:     float | None = None
    gpu_vram_peak_mb: float | None = None
    splat_count:      int | None = None
    splat_count_note: str = ""


@dataclass
class ComparativeMatrix:
    method:     str
    visual:     VisualMetrics     = field(default_factory=VisualMetrics)
    geometric:  GeometricMetrics  = field(default_factory=GeometricMetrics)
    cost:       CostMetrics       = field(default_factory=CostMetrics)
    notes:      list[str]         = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method":   self.method,
            "visual": {
                "psnr":          self.visual.psnr,
                "ssim":          self.visual.ssim,
                "lpips":         self.visual.lpips,
                "source_config": self.visual.source_config,
            },
            "geometric": {
                "chamfer_distance": self.geometric.chamfer_distance,
                "num_points_model": self.geometric.num_points_model,
                "num_points_gt":    self.geometric.num_points_gt,
            },
            "cost": {
                "elapsed_s":        self.cost.elapsed_s,
                "ram_delta_mb":     self.cost.ram_delta_mb,
                "gpu_vram_peak_mb": self.cost.gpu_vram_peak_mb,
                "splat_count":      self.cost.splat_count,
                "splat_count_note": self.cost.splat_count_note,
            },
            "notes": self.notes,
        }


# ── 1. Métricas Visuais via ns-eval ──────────────────────────────────────────
class VisualMetricsCollector:
    """Dispara ns-eval e extrai PSNR/SSIM/LPIPS do JSON gerado."""

    def collect(self, config_yml: Path) -> VisualMetrics:
        if not config_yml.exists():
            console.print(f"[yellow]ns-eval: config não encontrado → {config_yml}")
            return VisualMetrics(source_config=str(config_yml))

        console.print(f"[cyan]Rodando ns-eval → {config_yml.name}")
        cmd = [
            "ns-eval",
            "--load-config", str(config_yml),
            "--output-path",  str(_EVAL_OUTPUT),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603
        except subprocess.CalledProcessError as exc:
            console.print(f"[red]ns-eval falhou: {exc.stderr.decode()[:200]}")
            return VisualMetrics(source_config=str(config_yml))

        if not _EVAL_OUTPUT.exists():
            console.print("[red]ns-eval não gerou output JSON.")
            return VisualMetrics(source_config=str(config_yml))

        raw = json.loads(_EVAL_OUTPUT.read_text())

        # Nerfstudio coloca as métricas em "results" ou diretamente na raiz
        results = raw.get("results", raw)

        return VisualMetrics(
            psnr=results.get("psnr"),
            ssim=results.get("ssim"),
            lpips=results.get("lpips"),
            source_config=str(config_yml),
        )


# ── 2. Chamfer Distance via ns-export + open3d ────────────────────────────────
class GeometricMetricsCollector:
    """Exporta nuvem de pontos e calcula Chamfer Distance contra o ground truth."""

    def __init__(self, num_points: int = 1_000_000) -> None:
        self.num_points = num_points

    def collect(self, config_yml: Path) -> GeometricMetrics:
        _PC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        exported_ply = _PC_OUTPUT_DIR / "point_cloud.ply"

        # ── Exportar nuvem de pontos ──────────────────────────────────────────
        if not exported_ply.exists():
            if not config_yml.exists():
                console.print(f"[yellow]ns-export: config não encontrado → {config_yml}")
                return GeometricMetrics()

            console.print(f"[cyan]Exportando nuvem de pontos ({self.num_points:,} pts)...")
            cmd = [
                "ns-export", "pointcloud",
                "--load-config", str(config_yml),
                "--output-dir",  str(_PC_OUTPUT_DIR),
                "--num-points",  str(self.num_points),
		"--normal-method", "open3d",
            ]
            try:
                subprocess.run(cmd, check=True)  # noqa: S603
            except subprocess.CalledProcessError as exc:
                console.print(f"[red]ns-export falhou com código de saída: {exc.returncode}")
                return GeometricMetrics()
        else:
            console.print(f"[green]Nuvem de pontos já existe → {exported_ply}")

        # ── Carregar as duas nuvens ───────────────────────────────────────────
        try:
            import open3d as o3d  # noqa: PLC0415
        except ImportError:
            console.print("[yellow]open3d não disponível — usando scipy fallback.")
            return self._collect_scipy(exported_ply)

        model_pcd = o3d.io.read_point_cloud(str(exported_ply))
        model_pts = np.asarray(model_pcd.points)

        if not _GT_MESH.exists():
            console.print(f"[yellow]Ground truth não encontrado → {_GT_MESH}")
            return GeometricMetrics(
                num_points_model=len(model_pts),
            )

        gt_pcd = o3d.io.read_point_cloud(str(_GT_MESH))
        gt_pts = np.asarray(gt_pcd.points)

        cd = self._chamfer(model_pts, gt_pts)
        console.print(f"  [green]Chamfer Distance = {cd:.6f} m")

        return GeometricMetrics(
            chamfer_distance=round(float(cd), 6),
            num_points_model=len(model_pts),
            num_points_gt=len(gt_pts),
        )

    def _collect_scipy(self, ply_path: Path) -> GeometricMetrics:
        """Fallback sem open3d — usa scipy KDTree."""
        try:
            from scipy.spatial import cKDTree  # noqa: PLC0415
            model_pts = self._read_ply_xyz(ply_path)

            if not _GT_MESH.exists():
                return GeometricMetrics(num_points_model=len(model_pts))

            gt_pts = self._read_ply_xyz(_GT_MESH)
            cd = self._chamfer(model_pts, gt_pts)
            return GeometricMetrics(
                chamfer_distance=round(float(cd), 6),
                num_points_model=len(model_pts),
                num_points_gt=len(gt_pts),
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Chamfer fallback falhou: {exc}")
            return GeometricMetrics()

    @staticmethod
    def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
        from scipy.spatial import cKDTree  # noqa: PLC0415
        tree_b = cKDTree(b)
        tree_a = cKDTree(a)
        d_ab, _ = tree_b.query(a, k=1)
        d_ba, _ = tree_a.query(b, k=1)
        return float((d_ab.mean() + d_ba.mean()) / 2.0)

    @staticmethod
    def _read_ply_xyz(ply_path: Path) -> np.ndarray:
        """Leitura mínima de PLY ASCII/binário sem open3d."""
        try:
            from plyfile import PlyData  # noqa: PLC0415
            data = PlyData.read(str(ply_path))["vertex"]
            return np.stack(
                [data["x"], data["y"], data["z"]], axis=1
            ).astype(np.float32)
        except ImportError:
            pass
        # Fallback: parse ASCII PLY manual
        pts = []
        in_data = False
        with ply_path.open() as fh:
            for line in fh:
                if line.strip() == "end_header":
                    in_data = True
                    continue
                if in_data:
                    vals = line.split()
                    if len(vals) >= 3:
                        pts.append([float(v) for v in vals[:3]])
        return np.array(pts, dtype=np.float32)


# ── 3. Métricas de Custo ──────────────────────────────────────────────────────
class CostMetricsCollector:
    """
    Lê o profiler.jsonl para recuperar tempo/VRAM e
    lê o cabeçalho do .ply de splats para contar Gaussianas.
    """

    def collect(self, method_key: str, splat_ply: Path | None = None) -> CostMetrics:
        cost = CostMetrics()

        # ── Ler profiler.jsonl ────────────────────────────────────────────────
        if _PROFILER_JSONL.exists():
            records = [
                json.loads(l)
                for l in _PROFILER_JSONL.read_text().splitlines()
                if l.strip()
            ]
            # Pegar o registro mais recente do método
            matches = [r for r in records if r.get("method") == method_key]
            if matches:
                latest = matches[-1]
                cost.elapsed_s        = latest.get("elapsed_s")
                cost.ram_delta_mb     = latest.get("ram_delta_mb")
                cost.gpu_vram_peak_mb = latest.get("gpu_vram_peak_mb")

        # ── Contar splats no PLY ──────────────────────────────────────────────
        if splat_ply and splat_ply.exists():
            cost.splat_count = self._count_ply_vertices(splat_ply)
        elif splat_ply:
            cost.splat_count_note = (
                "Checkpoint splatfacto não disponível — "
                "treinamento interrompido por OOM (VRAM insuficiente com downscale=4)."
            )

        return cost

    @staticmethod
    def _count_ply_vertices(ply_path: Path) -> int | None:
        """Lê só o cabeçalho do PLY para extrair element vertex N."""
        try:
            with ply_path.open("rb") as fh:
                for raw_line in fh:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if line.startswith("element vertex"):
                        return int(line.split()[-1])
                    if line == "end_header":
                        break
        except Exception:  # noqa: BLE001
            pass
        return None


# ── 4. MatrixBuilder — Orquestrador ──────────────────────────────────────────
class MatrixBuilder:
    """
    Orquestra as três coletas e injeta "comparative_metrics"
    no validation_report.json existente.

    Parâmetros
    ----------
    nerf_config : Path
        Caminho para o config.yml do nerfacto treinado (M04).
    splat_ply : Path | None
        Caminho para o splat.ply do splatfacto (opcional — pode não existir).
    report_path : Path
        Caminho do validation_report.json a ser atualizado.
    """

    def __init__(
        self,
        nerf_config:  Path | None = None,
        splat_ply:    Path | None = None,
        report_path:  Path = _REPORT_JSON,
    ) -> None:
        self.nerf_config  = nerf_config
        self.splat_ply    = splat_ply
        self.report_path  = report_path

        self._visual_col   = VisualMetricsCollector()
        self._geo_col      = GeometricMetricsCollector()
        self._cost_col     = CostMetricsCollector()

    # ── descoberta automática de config ──────────────────────────────────────
    @staticmethod
    def find_latest_config(base_dir: Path) -> Path | None:
        """Encontra o config.yml mais recente dentro de base_dir."""
        configs = sorted(base_dir.rglob("config.yml"))
        return configs[-1] if configs else None

    # ── build ─────────────────────────────────────────────────────────────────
    def build(self) -> list[dict[str, Any]]:
        matrices: list[ComparativeMatrix] = []

        # ── M01 Glass (OOM) ──────────────────────────────────────────────────
        m01 = ComparativeMatrix(method="M01_Glass")
        m01.notes.append("OOM na RTX 4090: Reconstrução de camadas translúcidas causou explosão de Gaussianas.")
        m01.cost = self._cost_col.collect("M01_Glass")
        matrices.append(m01)

        # ── M02 Metal (OOM) ──────────────────────────────────────────────────
        m02 = ComparativeMatrix(method="M02_Metal")
        m02.notes.append("OOM na RTX 4090: SH=3 (48 coeficientes/gaussiana) saturou os 24GB de VRAM.")
        m02.cost = self._cost_col.collect("M02_Metal")
        matrices.append(m02)

        # ── M03 Floor ────────────────────────────────────────────────────────
        m03 = ComparativeMatrix(method="M03_Floor")
        m03.notes.append("Shader de pós-processamento 2D. Métricas volumétricas não se aplicam.")
        m03.cost = self._cost_col.collect("M03_Floor")
        matrices.append(m03)

        # ── M04 Nerfacto (Sucesso - Extrai Métricas) ─────────────────────────
        console.rule("[bold cyan]Matriz — Extraindo M04 Nerfacto")
        nerf_cfg = self.nerf_config or self.find_latest_config(
            _PROCESSED / "m04_vegetation" / "m04_nerf"
        )

        m04_nerf = ComparativeMatrix(method="M04_Nerfacto")
        if nerf_cfg:
            m04_nerf.visual    = self._visual_col.collect(nerf_cfg)
            m04_nerf.geometric = self._geo_col.collect(nerf_cfg)
        else:
            m04_nerf.notes.append("Configuração do nerfacto não encontrada.")

        m04_nerf.cost = self._cost_col.collect("M04_Vegetation")
        matrices.append(m04_nerf)

        # ── M04 Splatfacto (OOM) ─────────────────────────────────────────────
        m04_splat = ComparativeMatrix(method="M04_Splatfacto")
        m04_splat.notes.append("Treinamento interrompido: OOM mesmo com downscale=4.")
        # Como o profiler do M04 mede a rotina toda, pegamos o custo global
        m04_splat.cost = self._cost_col.collect("M04_Vegetation", self.splat_ply) 
        matrices.append(m04_splat)

        # ── M05 Concrete ─────────────────────────────────────────────────────
        m05 = ComparativeMatrix(method="M05_Concrete")
        m05.notes.append("Inspeção estrutural via Visão Computacional Clássica (2D).")
        m05.cost = self._cost_col.collect("M05_Concrete")
        matrices.append(m05)

        return [m.to_dict() for m in matrices]

    def inject_into_report(self) -> Path:
        """
        Lê o validation_report.json, injeta comparative_metrics e salva.
        """
        matrix_data = self.build()

        if self.report_path.exists():
            report = json.loads(self.report_path.read_text())
        else:
            report = []

        # Se o report for uma lista, embrulhar
        if isinstance(report, list):
            wrapped = {
                "validation_results": report,
                "comparative_metrics": matrix_data,
            }
        else:
            wrapped = report
            wrapped["comparative_metrics"] = matrix_data

        self.report_path.write_text(json.dumps(wrapped, indent=2))
        console.print(f"\n[bold green]✓ Matriz injetada → {self.report_path}")
        return self.report_path

    # ── print tabela terminal ─────────────────────────────────────────────────
    def print_matrix(self, matrices: list[dict[str, Any]]) -> None:
        table = Table(
            title="Matriz Comparativa — DTVF",
            show_lines=True,
        )
        table.add_column("Método",          style="cyan",   min_width=16)
        table.add_column("PSNR (dB)",       justify="right")
        table.add_column("SSIM",            justify="right")
        table.add_column("LPIPS",           justify="right")
        table.add_column("Chamfer (m)",     justify="right")
        table.add_column("Tempo (s)",       justify="right")
        table.add_column("VRAM MB",         justify="right")
        table.add_column("Splats",          justify="right")

        for m in matrices:
            v  = m.get("visual",    {})
            g  = m.get("geometric", {})
            c  = m.get("cost",      {})

            def _fmt(val: Any, decimals: int = 3) -> str:
                return f"{val:.{decimals}f}" if val is not None else "—"

            splat_val = str(c.get("splat_count") or "—")
            if c.get("splat_count_note") and not c.get("splat_count"):
                splat_val = "[yellow]OOM[/]"

            table.add_row(
                m["method"],
                _fmt(v.get("psnr"),  2),
                _fmt(v.get("ssim"),  4),
                _fmt(v.get("lpips"), 4),
                _fmt(g.get("chamfer_distance"), 6),
                _fmt(c.get("elapsed_s"), 1),
                _fmt(c.get("gpu_vram_peak_mb"), 0),
                splat_val,
            )

        console.print(table)
