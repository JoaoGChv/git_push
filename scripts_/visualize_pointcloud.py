#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rich.console import Console

console = Console()
sys.path.insert(0, str(Path(__file__).parent.parent))

_DEFAULT_PLY  = Path("data/processed/pointcloud/point_cloud.ply")
_OUT_DIR      = Path("data/processed/visualizations/pointcloud")


# ── Leitura do PLY ────────────────────────────────────────────────────────────
def load_ply(ply_path: Path) -> np.ndarray:
    """Retorna array (N, 3) com XYZ. Tenta open3d, depois fallback manual."""
    try:
        import open3d as o3d  # noqa: PLC0415
        pcd = o3d.io.read_point_cloud(str(ply_path))
        pts = np.asarray(pcd.points, dtype=np.float32)
        console.print(f"[green]open3d carregou {len(pts):,} pontos")
        return pts
    except ImportError:
        pass

    # Fallback: plyfile
    try:
        from plyfile import PlyData  # noqa: PLC0415
        data = PlyData.read(str(ply_path))["vertex"]
        pts = np.stack(
            [data["x"], data["y"], data["z"]], axis=1
        ).astype(np.float32)
        console.print(f"[green]plyfile carregou {len(pts):,} pontos")
        return pts
    except ImportError:
        pass

    # Fallback manual ASCII
    console.print("[yellow]Usando parser ASCII manual (lento para nuvens grandes)")
    pts = []
    in_data = False
    with ply_path.open() as fh:
        for line in fh:
            stripped = line.strip()
            if stripped == "end_header":
                in_data = True
                continue
            if in_data:
                vals = stripped.split()
                if len(vals) >= 3:
                    try:
                        pts.append([float(vals[0]), float(vals[1]), float(vals[2])])
                    except ValueError:
                        continue
    return np.array(pts, dtype=np.float32)


# ── Renders 360° ──────────────────────────────────────────────────────────────
def render_360(pts: np.ndarray, out_dir: Path, n_views: int = 8) -> list[Path]:
    """
    Projeta a nuvem em N ângulos de azimute e salva um PNG por vista.
    Usa projeção ortográfica simples (sem OpenGL).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Normalizar para caber em [-1, 1]
    center = pts.mean(axis=0)
    pts_c  = pts - center
    scale  = np.abs(pts_c).max()
    pts_n  = pts_c / (scale + 1e-8)

    # Subamostrar para velocidade (máx 200k pontos no plot)
    if len(pts_n) > 200_000:
        idx   = np.random.default_rng(42).choice(len(pts_n), 200_000, replace=False)
        pts_n = pts_n[idx]

    angles = np.linspace(0, 360, n_views, endpoint=False)

    for i, az in enumerate(angles):
        az_rad = np.deg2rad(az)
        el_rad = np.deg2rad(20)          # elevação fixa em 20°

        # Matriz de rotação azimute + elevação
        Rz = np.array([
            [ np.cos(az_rad), np.sin(az_rad), 0],
            [-np.sin(az_rad), np.cos(az_rad), 0],
            [0,               0,              1],
        ])
        Rx = np.array([
            [1, 0,               0             ],
            [0, np.cos(el_rad), -np.sin(el_rad)],
            [0, np.sin(el_rad),  np.cos(el_rad)],
        ])
        R    = Rx @ Rz
        proj = pts_n @ R.T           # (N, 3)
        x, y = proj[:, 0], proj[:, 2]

        fig, ax = plt.subplots(figsize=(8, 8), facecolor="#0f172a")
        ax.set_facecolor("#0f172a")
        ax.scatter(x, y, s=0.15, c=proj[:, 1],
                   cmap="viridis", alpha=0.6, linewidths=0)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            f"Point Cloud — {len(pts):,} pts | Az={az:.0f}°",
            color="#e2e8f0", fontsize=11, pad=8
        )
        out_path = out_dir / f"view_{i:02d}_az{az:.0f}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(out_path)
        console.print(f"  [cyan]✓[/] {out_path.name}")

    return saved


# ── Grid comparativo ──────────────────────────────────────────────────────────
def render_grid(views: list[Path], out_dir: Path) -> Path:
    """Monta um grid 2×4 com todas as vistas em um único PNG."""
    from PIL import Image  # noqa: PLC0415

    n    = len(views)
    cols = 4
    rows = (n + cols - 1) // cols
    imgs = [Image.open(p) for p in views]
    w, h = imgs[0].size

    grid = Image.new("RGB", (w * cols, h * rows), color=(15, 23, 42))
    for idx, img in enumerate(imgs):
        r, c = divmod(idx, cols)
        grid.paste(img, (c * w, r * h))

    out = out_dir / "pointcloud_360_grid.png"
    grid.save(out)
    console.print(f"[bold green]Grid salvo → {out}")
    return out


# ── Estatísticas ──────────────────────────────────────────────────────────────
def render_stats(pts: np.ndarray, out_dir: Path) -> Path:
    """Gera figura com bounding box, histograma de distâncias e info textual."""
    out_dir.mkdir(parents=True, exist_ok=True)

    bb_min = pts.min(axis=0)
    bb_max = pts.max(axis=0)
    extent = bb_max - bb_min
    center = pts.mean(axis=0)

    # Distâncias ao centróide
    dists = np.linalg.norm(pts - center, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0f172a")

    # Histograma
    ax = axes[0]
    ax.set_facecolor("#1e293b")
    ax.hist(dists, bins=80, color="#38bdf8", edgecolor="#0f172a", linewidth=0.3)
    ax.set_title("Distribuição de Distâncias ao Centróide",
                 color="#e2e8f0", fontsize=10)
    ax.set_xlabel("Distância (m)", color="#94a3b8")
    ax.set_ylabel("Frequência",    color="#94a3b8")
    ax.tick_params(colors="#94a3b8")
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")

    # Info textual
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    ax2.axis("off")
    info_lines = [
        f"Total de pontos : {len(pts):,}",
        "",
        f"Bounding Box",
        f"  X : {bb_min[0]:.3f} → {bb_max[0]:.3f}  ({extent[0]:.3f} m)",
        f"  Y : {bb_min[1]:.3f} → {bb_max[1]:.3f}  ({extent[1]:.3f} m)",
        f"  Z : {bb_min[2]:.3f} → {bb_max[2]:.3f}  ({extent[2]:.3f} m)",
        "",
        f"Centróide       : ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})",
        f"Dist. média     : {dists.mean():.4f} m",
        f"Dist. máxima    : {dists.max():.4f} m",
        f"Dist. mínima    : {dists.min():.4f} m",
        f"Desvio padrão   : {dists.std():.4f} m",
    ]
    ax2.text(
        0.05, 0.95, "\n".join(info_lines),
        transform=ax2.transAxes,
        va="top", ha="left",
        fontsize=10, color="#e2e8f0",
        fontfamily="monospace",
    )
    ax2.set_title("Métricas da Nuvem de Pontos",
                  color="#e2e8f0", fontsize=10)

    fig.tight_layout()
    out = out_dir / "pointcloud_stats.png"
    fig.savefig(out, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    console.print(f"[bold green]Stats salvas → {out}")

    # Salvar TXT também
    txt = out_dir / "pointcloud_stats.txt"
    txt.write_text("\n".join(info_lines))

    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualiza a Point Cloud do M04 Nerfacto."
    )
    parser.add_argument(
        "--ply", type=Path, default=_DEFAULT_PLY,
        help=f"Caminho do .ply (padrão: {_DEFAULT_PLY})"
    )
    parser.add_argument(
        "--views", type=int, default=8,
        help="Número de ângulos no giro 360° (padrão: 8)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=_OUT_DIR,
    )
    args = parser.parse_args()

    if not args.ply.exists():
        console.print(f"[red]PLY não encontrado: {args.ply}")
        sys.exit(1)

    console.rule("[bold cyan]Visualização — Point Cloud M04")
    pts = load_ply(args.ply)

    console.print(f"[cyan]Gerando {args.views} vistas 360°...")
    views = render_360(pts, args.out_dir, n_views=args.views)

    console.print("[cyan]Montando grid...")
    render_grid(views, args.out_dir)

    console.print("[cyan]Calculando estatísticas...")
    render_stats(pts, args.out_dir)

    console.print(f"\n[bold green]✓ Tudo salvo em {args.out_dir}")


if __name__ == "__main__":
    main()
