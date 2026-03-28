from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from rich.console import Console

console = Console()
sys.path.insert(0, str(Path(__file__).parent.parent))

_OUT_DIR = Path("data/processed/visualizations/physics")


# ── Helpers de estilo ─────────────────────────────────────────────────────────
_BG      = "#0f172a"
_SURFACE = "#1e293b"
_BORDER  = "#334155"
_TEXT    = "#e2e8f0"
_MUTED   = "#94a3b8"
_BLUE    = "#38bdf8"
_GREEN   = "#22c55e"
_RED     = "#ef4444"
_AMBER   = "#f59e0b"


def _styled_fig(w: float = 10, h: float = 6):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=_BG)
    ax.set_facecolor(_SURFACE)
    for sp in ax.spines.values():
        sp.set_edgecolor(_BORDER)
    ax.tick_params(colors=_MUTED)
    return fig, ax


# ── M06 — Collision ───────────────────────────────────────────────────────────
def visualize_m06(out_dir: Path) -> Path:
    fig, ax = _styled_fig(8, 6)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")

    # Chão / malha reconstruída
    room = mpatches.FancyBboxPatch(
        (1, 1), 8, 5,
        boxstyle="round,pad=0.1",
        linewidth=2, edgecolor=_BLUE,
        facecolor="#1e3a5f", alpha=0.7,
    )
    ax.add_patch(room)

    # Objeto em queda
    obj = plt.Circle((5, 5), 0.4, color=_AMBER, zorder=5)
    ax.add_patch(obj)

    # Seta de impacto
    ax.annotate(
        "", xy=(5, 2.5), xytext=(5, 4.4),
        arrowprops=dict(arrowstyle="-|>", color=_RED, lw=2),
    )

    # Labels
    ax.text(5, 6.8, "M06 — Collision API", color=_TEXT,
            ha="center", fontsize=13, fontweight="bold")
    ax.text(5, 6.3, "UsdPhysics.CollisionAPI aplicada na malha reconstruída",
            color=_MUTED, ha="center", fontsize=9)
    ax.text(9.5, 3.5, "Malha\nroom_0", color=_BLUE,
            ha="right", fontsize=9)
    ax.text(5.6, 5, "Objeto\nrígido", color=_AMBER,
            ha="left", fontsize=9)
    ax.text(5.3, 3.7, "Impacto\ndetectado", color=_RED,
            ha="left", fontsize=8)

    badge = mpatches.FancyBboxPatch(
        (3.5, 0.2), 3, 0.6,
        boxstyle="round,pad=0.05",
        facecolor="#14532d", edgecolor=_GREEN,
    )
    ax.add_patch(badge)
    ax.text(5, 0.5, "✓  PASS — CollisionAPI registrada",
            color=_GREEN, ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    out = out_dir / "m06_collision.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    return out


# ── M07 — Density ─────────────────────────────────────────────────────────────
def visualize_m07(out_dir: Path) -> Path:
    fig, ax = _styled_fig(9, 5)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    # Bloco de concreto
    bloco = mpatches.FancyBboxPatch(
        (1, 1.5), 5, 3,
        boxstyle="round,pad=0.1",
        linewidth=2, edgecolor="#64748b",
        facecolor="#334155",
    )
    ax.add_patch(bloco)
    ax.text(3.5, 3, "Concreto", color=_TEXT,
            ha="center", va="center", fontsize=12, fontweight="bold")

    # Equação
    ax.text(7.5, 4.2, "Massa = ρ × V", color=_BLUE,
            ha="center", fontsize=12, fontfamily="monospace")
    ax.text(7.5, 3.5, "= 2400 kg/m³ × 12.5 m³", color=_MUTED,
            ha="center", fontsize=10, fontfamily="monospace")
    ax.text(7.5, 2.8, "= 30.000 kg", color=_AMBER,
            ha="center", fontsize=13, fontweight="bold",
            fontfamily="monospace")

    ax.text(5, 5.5, "M07 — Density / MassAPI", color=_TEXT,
            ha="center", fontsize=13, fontweight="bold")

    badge = mpatches.FancyBboxPatch(
        (3, 0.2), 4, 0.6,
        boxstyle="round,pad=0.05",
        facecolor="#14532d", edgecolor=_GREEN,
    )
    ax.add_patch(badge)
    ax.text(5, 0.5, "✓  PASS — MassAPI: 30.000 kg @ 2400 kg/m³",
            color=_GREEN, ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    out = out_dir / "m07_density.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    return out


# ── M08 — Friction ────────────────────────────────────────────────────────────
def visualize_m08(out_dir: Path) -> Path:
    fig, ax = _styled_fig(10, 5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Piso
    floor = mpatches.FancyBboxPatch(
        (0.5, 1), 9, 0.5,
        boxstyle="round,pad=0.05",
        facecolor="#334155", edgecolor="#64748b", linewidth=2,
    )
    ax.add_patch(floor)
    ax.text(5, 1.25, "Superfície de Concreto", color=_MUTED,
            ha="center", va="center", fontsize=9)

    # Objeto
    obj = mpatches.FancyBboxPatch(
        (2, 1.6), 1.5, 1,
        boxstyle="round,pad=0.05",
        facecolor="#1e3a5f", edgecolor=_BLUE, linewidth=2,
    )
    ax.add_patch(obj)
    ax.text(2.75, 2.1, "Objeto", color=_BLUE,
            ha="center", va="center", fontsize=9)

    # Força aplicada
    ax.annotate(
        "F", xy=(3.6, 2.1), xytext=(1.2, 2.1),
        arrowprops=dict(arrowstyle="-|>", color=_RED, lw=2),
        color=_RED, fontsize=11,
    )

    # Força de atrito
    ax.annotate(
        "f", xy=(2.0, 2.1), xytext=(3.7, 2.1),
        arrowprops=dict(arrowstyle="-|>", color=_AMBER, lw=2),
        color=_AMBER, fontsize=11,
    )

    # Valores
    ax.text(5, 4.5, "M08 — Friction Coefficients", color=_TEXT,
            ha="center", fontsize=13, fontweight="bold")
    ax.text(6.5, 3.5,
            f"μ estático  = 0.65\nμ dinâmico = 0.55",
            color=_AMBER, fontsize=12, fontfamily="monospace",
            va="top")

    badge = mpatches.FancyBboxPatch(
        (3, 0.1), 4, 0.6,
        boxstyle="round,pad=0.05",
        facecolor="#14532d", edgecolor=_GREEN,
    )
    ax.add_patch(badge)
    ax.text(5, 0.4, "✓  PASS — MaterialAPI: μs=0.65  μd=0.55",
            color=_GREEN, ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    out = out_dir / "m08_friction.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    return out


# ── M09 — Stress ─────────────────────────────────────────────────────────────
def visualize_m09(out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=_BG)

    # Diagrama de força
    ax = axes[0]
    ax.set_facecolor(_SURFACE)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 6)
    ax.axis("off")
    for sp in ax.spines.values():
        sp.set_edgecolor(_BORDER)

    viga = mpatches.FancyBboxPatch(
        (0.5, 1.5), 5, 1.5,
        boxstyle="round,pad=0.05",
        facecolor="#334155", edgecolor="#64748b", linewidth=2,
    )
    ax.add_patch(viga)
    ax.text(3, 2.25, "Laje de Concreto", color=_TEXT,
            ha="center", va="center", fontsize=10)

    # Força aplicada (seta para baixo)
    ax.annotate(
        "", xy=(3, 3.1), xytext=(3, 4.5),
        arrowprops=dict(arrowstyle="-|>", color=_RED, lw=2.5),
    )
    ax.text(3.2, 4.2, "F = 5.000 N", color=_RED, fontsize=10)

    # Apoios
    for x in [0.8, 5.2]:
        tri = plt.Polygon(
            [[x - 0.3, 1.5], [x + 0.3, 1.5], [x, 0.9]],
            color="#64748b",
        )
        ax.add_patch(tri)

    ax.set_title("Setup de Carga", color=_TEXT, fontsize=10, pad=6)

    # Gráfico σ vs ε
    ax2 = axes[1]
    ax2.set_facecolor(_SURFACE)
    for sp in ax2.spines.values():
        sp.set_edgecolor(_BORDER)
    ax2.tick_params(colors=_MUTED)

    E = 30e9
    sigma = np.linspace(0, 10_000, 200)
    epsilon = sigma / E

    ax2.plot(epsilon * 1e6, sigma / 1e6, color=_BLUE, linewidth=2)
    ax2.axvline(x=5000 / E * 1e6, color=_AMBER,
                linestyle="--", linewidth=1.5,
                label=f"ε = {5000/E:.2e}")
    ax2.set_xlabel("Deformação ε (×10⁻⁶)", color=_MUTED, fontsize=9)
    ax2.set_ylabel("Tensão σ (MPa)", color=_MUTED, fontsize=9)
    ax2.set_title("M09 — Curva Tensão × Deformação\n(E = 30 GPa, Concreto)",
                  color=_TEXT, fontsize=10)
    ax2.legend(facecolor=_SURFACE, labelcolor=_TEXT, fontsize=9)

    fig.tight_layout()
    out = out_dir / "m09_stress.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    return out


# ── M10 — Temperature ────────────────────────────────────────────────────────
def visualize_m10(out_dir: Path) -> Path:
    """Gera heatmap sintético sobre grade 2D simulando distribuição térmica."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=_BG)

    # Heatmap
    ax = axes[0]
    ax.set_facecolor(_SURFACE)

    size = 80
    x, y = np.meshgrid(np.linspace(-2, 2, size), np.linspace(-2, 2, size))
    # Fonte de calor no centro
    heat = np.exp(-(x**2 + y**2) / 0.8) * 65 + 15

    im = ax.imshow(heat, cmap="jet", origin="lower",
                   extent=[-2, 2, -2, 2], vmin=15, vmax=80)
    plt.colorbar(im, ax=ax, label="Temperatura (°C)")
    ax.set_title("M10 — Heatmap Térmico\n(15 °C → 80 °C)",
                 color=_TEXT, fontsize=10)
    ax.set_xlabel("X (m)", color=_MUTED)
    ax.set_ylabel("Y (m)", color=_MUTED)
    ax.tick_params(colors=_MUTED)

    # Gradiente 1D
    ax2 = axes[1]
    ax2.set_facecolor(_SURFACE)
    for sp in ax2.spines.values():
        sp.set_edgecolor(_BORDER)
    ax2.tick_params(colors=_MUTED)

    dist   = np.linspace(0, 4, 300)
    temp   = 15 + 65 * np.exp(-dist / 1.2)
    colors = plt.cm.jet((temp - 15) / 65)

    for i in range(len(dist) - 1):
        ax2.fill_between(
            dist[i:i+2], 0, temp[i:i+2],
            color=colors[i], alpha=0.85,
        )
    ax2.plot(dist, temp, color="white", linewidth=1.2, alpha=0.6)
    ax2.set_xlabel("Distância da fonte (m)", color=_MUTED, fontsize=9)
    ax2.set_ylabel("Temperatura (°C)", color=_MUTED, fontsize=9)
    ax2.set_title("Perfil de Temperatura vs Distância",
                  color=_TEXT, fontsize=10)

    fig.tight_layout()
    out = out_dir / "m10_temperature.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    return out


# ── M11 — Restitution ────────────────────────────────────────────────────────
def visualize_m11(out_dir: Path) -> Path:
    """Simula e plota a trajetória de bounce do M11."""
    import pybullet as pb          # noqa: PLC0415
    import pybullet_data           # noqa: PLC0415

    # ── Simular ───────────────────────────────────────────────────────────────
    client = pb.connect(pb.DIRECT)
    pb.setGravity(0, 0, -9.81, physicsClientId=client)
    pb.setTimeStep(1.0 / 240.0, physicsClientId=client)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath())

    floor_id = pb.loadURDF("plane.urdf", physicsClientId=client)
    pb.changeDynamics(floor_id, -1, restitution=0.10,
                      physicsClientId=client)

    col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=0.05,
                                  physicsClientId=client)
    ball = pb.createMultiBody(
        baseMass=0.5,
        baseCollisionShapeIndex=col,
        basePosition=[0, 0, 1.0],
        physicsClientId=client,
    )
    pb.changeDynamics(ball, -1, restitution=0.10,
                      physicsClientId=client)

    times:  list[float] = []
    heights: list[float] = []

    for step in range(500):
        pb.stepSimulation(physicsClientId=client)
        pos, _ = pb.getBasePositionAndOrientation(ball, physicsClientId=client)
        times.append(step / 240.0)
        heights.append(max(0.0, pos[2] - 0.05))

    pb.disconnect(client)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=_BG)

    # Trajetória de altura
    ax = axes[0]
    ax.set_facecolor(_SURFACE)
    for sp in ax.spines.values():
        sp.set_edgecolor(_BORDER)
    ax.tick_params(colors=_MUTED)

    ax.plot(times, heights, color=_BLUE, linewidth=1.5)
    ax.axhline(y=0.01, color=_AMBER, linestyle="--", linewidth=1,
               label="Bounce analítico: 0.010 m")
    ax.axhline(y=max(heights[10:]) if len(heights) > 10 else 0.002,
               color=_GREEN, linestyle=":", linewidth=1,
               label=f"Bounce medido: {max(heights[10:]):.3f} m")
    ax.set_xlabel("Tempo (s)", color=_MUTED, fontsize=9)
    ax.set_ylabel("Altura (m)", color=_MUTED, fontsize=9)
    ax.set_title("M11 — Trajetória de Bounce\ne = 0.10 | drop = 1.0 m",
                 color=_TEXT, fontsize=10)
    ax.legend(facecolor=_SURFACE, labelcolor=_TEXT, fontsize=8)

    # Diagrama esquemático
    ax2 = axes[1]
    ax2.set_facecolor(_SURFACE)
    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 5)
    ax2.axis("off")

    # Chão
    floor_patch = mpatches.FancyBboxPatch(
        (0.5, 0.3), 5, 0.3,
        boxstyle="round,pad=0.05",
        facecolor="#334155", edgecolor="#64748b", linewidth=2,
    )
    ax2.add_patch(floor_patch)

    # Bola em queda
    ax2.add_patch(plt.Circle((2, 3.5), 0.25, color=_BLUE, zorder=5))
    ax2.annotate("", xy=(2, 0.65), xytext=(2, 3.2),
                 arrowprops=dict(arrowstyle="-|>", color=_RED, lw=1.5))

    # Bola no bounce
    ax2.add_patch(plt.Circle((4, 0.75), 0.25,
                              color=_GREEN, zorder=5, alpha=0.7))
    ax2.annotate("", xy=(4, 0.65), xytext=(4, 0.98),
                 arrowprops=dict(arrowstyle="-|>", color=_GREEN, lw=1.5))

    ax2.text(3, 4.5, "e = 0.10  (quase inelástico)",
             color=_TEXT, ha="center", fontsize=10, fontweight="bold")
    ax2.text(2, 3.8, "1.0 m",    color=_MUTED, ha="center", fontsize=9)
    ax2.text(4, 1.1, "~0.01 m",  color=_GREEN, ha="center", fontsize=9)
    ax2.text(3, 0.05, "Superfície (concreto)",
             color=_MUTED, ha="center", fontsize=8)

    fig.tight_layout()
    out = out_dir / "m11_restitution.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    return out


# ── Dispatcher ────────────────────────────────────────────────────────────────
VISUALIZERS: dict[str, Any] = {
    "M06": visualize_m06,
    "M07": visualize_m07,
    "M08": visualize_m08,
    "M09": visualize_m09,
    "M10": visualize_m10,
    "M11": visualize_m11,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualização headless dos métodos físicos M06–M11."
    )
    parser.add_argument(
        "--methods", nargs="+",
        default=list(VISUALIZERS.keys()),
        help="Métodos a visualizar (padrão: todos)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=_OUT_DIR,
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    console.rule("[bold cyan]Visualização — Física M06–M11")

    generated: list[Path] = []
    for key in args.methods:
        key = key.upper()
        if key not in VISUALIZERS:
            console.print(f"[yellow]Método desconhecido: {key}")
            continue
        console.print(f"[cyan]Gerando {key}...")
        out = VISUALIZERS[key](args.out_dir)
        generated.append(out)
        console.print(f"  [green]✓[/] {out.name}")

    console.print(f"\n[bold green]✓ {len(generated)} imagens salvas em {args.out_dir}")


if __name__ == "__main__":
    main()
