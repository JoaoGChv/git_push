#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from rich.console import Console

console = Console()
sys.path.insert(0, str(Path(__file__).parent.parent))

_PROCESSED   = Path("data/processed")
_RAW_IMAGES  = Path("data/raw/replica/room_0/images_4")
_OUT_DIR     = Path("data/processed/visualizations/nerf_renders")
_RENDER_DIR  = Path("data/processed/renders/m04_nerf")


# ── Descoberta automática do config ───────────────────────────────────────────
def find_latest_config(base: Path) -> Path | None:
    configs = sorted(base.rglob("config.yml"))
    return configs[-1] if configs else None


# ── Executar ns-render ────────────────────────────────────────────────────────
def run_ns_render(config: Path, out_dir: Path) -> bool:
    """
    Dispara ns-render dataset para gerar imagens renderizadas
    contra o conjunto de validação do nerfstudio.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ns-render", "dataset",
        "--load-config",       str(config),
        "--output-path",       str(out_dir),
        "--rendered-output-names", "rgb",
        "--split",             "val",
    ]

    console.print(f"[cyan]Rodando ns-render...")
    console.print(f"  config : {config}")
    console.print(f"  output : {out_dir}")

    try:
        result = subprocess.run(
            cmd, check=True,
            capture_output=False,   # mostra output em tempo real
        )
        return result.returncode == 0
    except subprocess.CalledProcessError as exc:
        console.print(f"[red]ns-render falhou (código {exc.returncode})")
        return False
    except FileNotFoundError:
        console.print("[red]ns-render não encontrado no PATH.")
        return False


# ── Montar grids comparativos ─────────────────────────────────────────────────
def build_comparison_grid(
    render_dir: Path,
    gt_dir: Path,
    out_dir: Path,
    num_frames: int = 12,
) -> Path | None:
    """
    Para cada frame renderizado, busca a imagem real correspondente
    e monta um grid lado a lado: [Real | Renderizado | Diferença].
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered = sorted(render_dir.rglob("*.png"))
    if not rendered:
        # Tentar jpg
        rendered = sorted(render_dir.rglob("*.jpg"))
    if not rendered:
        console.print(f"[yellow]Nenhum render encontrado em {render_dir}")
        return None

    # Amostrar N frames uniformemente
    indices = np.linspace(0, len(rendered) - 1, min(num_frames, len(rendered)),
                          dtype=int)
    sampled = [rendered[i] for i in indices]

    console.print(f"[cyan]Montando grid com {len(sampled)} frames...")

    panels: list[np.ndarray] = []

    for rnd_path in sampled:
        # Buscar ground truth pelo nome do frame
        gt_candidates = list(gt_dir.glob(f"*{rnd_path.stem}*"))
        if not gt_candidates:
            # Tentar só pelo índice numérico
            stem_num = "".join(filter(str.isdigit, rnd_path.stem))
            gt_candidates = list(gt_dir.glob(f"*{stem_num}*"))

        rnd_img = np.asarray(
            Image.open(rnd_path).convert("RGB"), dtype=np.float32
        ) / 255.0

        if gt_candidates:
            gt_img = np.asarray(
                Image.open(gt_candidates[0]).convert("RGB").resize(
                    (rnd_img.shape[1], rnd_img.shape[0])
                ),
                dtype=np.float32
            ) / 255.0
            diff = np.abs(rnd_img - gt_img)
            # Normalizar diff para visualização
            diff_vis = diff / (diff.max() + 1e-8)
            panel = np.concatenate([gt_img, rnd_img, diff_vis], axis=1)
        else:
            # Sem GT: só o render
            panel = rnd_img

        panels.append(panel)

    if not panels:
        return None

    # Garantir mesma largura
    min_w = min(p.shape[1] for p in panels)
    min_h = min(p.shape[0] for p in panels)
    panels = [p[:min_h, :min_w] for p in panels]

    # Montar grid vertical (um frame por linha)
    cols = 1
    rows = len(panels)
    grid_h = min_h * rows
    grid_w = min_w * cols
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.float32)

    for i, panel in enumerate(panels):
        r = i // cols
        c = i % cols
        y0, y1 = r * min_h, r * min_h + min_h
        x0, x1 = c * min_w, c * min_w + min_w
        grid[y0:y1, x0:x1] = panel

    out = out_dir / "comparison_grid.png"
    Image.fromarray((grid * 255).astype(np.uint8)).save(out)
    console.print(f"[bold green]Grid comparativo salvo → {out}")
    return out


# ── Gráfico de PSNR por frame ─────────────────────────────────────────────────
def plot_psnr_per_frame(
    render_dir: Path,
    gt_dir: Path,
    out_dir: Path,
) -> Path | None:
    """Calcula PSNR frame a frame e plota o gráfico."""
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered = sorted(render_dir.rglob("*.png"))
    if not rendered:
        rendered = sorted(render_dir.rglob("*.jpg"))
    if not rendered:
        return None

    psnrs: list[float] = []
    frame_ids: list[int] = []

    for idx, rnd_path in enumerate(rendered):
        stem_num = "".join(filter(str.isdigit, rnd_path.stem))
        gt_candidates = list(gt_dir.glob(f"*{rnd_path.stem}*"))
        if not gt_candidates and stem_num:
            gt_candidates = list(gt_dir.glob(f"*{stem_num}*"))
        if not gt_candidates:
            continue

        rnd = np.asarray(
            Image.open(rnd_path).convert("RGB"), dtype=np.float32
        )
        gt = np.asarray(
            Image.open(gt_candidates[0]).convert("RGB").resize(
                (rnd.shape[1], rnd.shape[0])
            ),
            dtype=np.float32
        )
        mse = np.mean((rnd - gt) ** 2)
        if mse > 0:
            psnr = 10 * np.log10((255.0 ** 2) / mse)
            psnrs.append(psnr)
            frame_ids.append(idx)

    if not psnrs:
        console.print("[yellow]PSNR por frame: nenhum par GT/render encontrado.")
        return None

    fig, ax = plt.subplots(figsize=(12, 4), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    ax.plot(frame_ids, psnrs, color="#38bdf8", linewidth=1.2, alpha=0.8)
    ax.axhline(
        y=np.mean(psnrs), color="#f59e0b", linewidth=1.0,
        linestyle="--", label=f"Média: {np.mean(psnrs):.2f} dB"
    )
    ax.axhline(
        y=30, color="#22c55e", linewidth=0.8,
        linestyle=":", label="Limiar qualidade (30 dB)"
    )
    ax.set_xlabel("Frame", color="#94a3b8")
    ax.set_ylabel("PSNR (dB)", color="#94a3b8")
    ax.set_title("PSNR por Frame — M04 Nerfacto vs Ground Truth",
                 color="#e2e8f0", fontsize=11)
    ax.tick_params(colors="#94a3b8")
    ax.legend(facecolor="#1e293b", labelcolor="#e2e8f0", fontsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    fig.tight_layout()

    out = out_dir / "psnr_per_frame.png"
    fig.savefig(out, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    console.print(f"[bold green]Gráfico PSNR salvo → {out}")
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Renderiza o nerfacto M04 e monta grids comparativos."
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="config.yml do nerfacto. Se omitido, busca automaticamente."
    )
    parser.add_argument(
        "--num-frames", type=int, default=12,
        help="Frames a amostrar no grid (padrão: 12)"
    )
    parser.add_argument(
        "--skip-render", action="store_true",
        help="Pular o ns-render se os renders já existem"
    )
    parser.add_argument(
        "--gt-dir", type=Path, default=_RAW_IMAGES,
        help="Pasta com imagens originais (ground truth)"
    )
    args = parser.parse_args()

    # Descobrir config
    config = args.config or find_latest_config(
        _PROCESSED / "m04_vegetation" / "m04_nerf"
    )
    if config is None:
        console.print("[red]Config nerfacto não encontrado.")
        sys.exit(1)

    console.rule("[bold cyan]Visualização — Nerfacto M04")
    console.print(f"  config : {config}")

    # Etapa 1: renderizar
    if not args.skip_render:
        ok = run_ns_render(config, _RENDER_DIR)
        if not ok:
            console.print(
                "[yellow]ns-render falhou. "
                "Tente --skip-render se já existem renders em disco."
            )
            sys.exit(1)
    else:
        console.print("[yellow]Pulando ns-render (--skip-render ativo)")

    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Etapa 2: grids
    build_comparison_grid(
        render_dir=_RENDER_DIR,
        gt_dir=args.gt_dir,
        out_dir=_OUT_DIR,
        num_frames=args.num_frames,
    )

    # Etapa 3: PSNR por frame
    plot_psnr_per_frame(
        render_dir=_RENDER_DIR,
        gt_dir=args.gt_dir,
        out_dir=_OUT_DIR,
    )

    console.print(f"\n[bold green]✓ Visualizações salvas em {_OUT_DIR}")


if __name__ == "__main__":
    main()
