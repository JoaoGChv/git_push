#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from rich.console import Console

console = Console()
sys.path.insert(0, str(Path(__file__).parent.parent))

_IMG_DIR    = Path("data/raw/replica/room_0/images")
_REPORT_JSON = Path("data/processed/m05_concrete/m05_crack_report.json")
_OUT_DIR    = Path("data/processed/visualizations/cracks")

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    console.print("[yellow]OpenCV não disponível — usando Pillow fallback")


# ── Detecção de bordas ────────────────────────────────────────────────────────
def detect_edges(gray: np.ndarray) -> np.ndarray:
    if _HAS_CV2:
        return cv2.Canny(gray, threshold1=50, threshold2=150)
    # Fallback Pillow
    pil = Image.fromarray(gray).filter(ImageFilter.FIND_EDGES)
    return np.asarray(pil)


# ── Overlay colorido ──────────────────────────────────────────────────────────
def overlay_edges(
    rgb: np.ndarray,
    edges: np.ndarray,
    color: tuple[int, int, int] = (255, 50, 50),
    alpha: float = 0.75,
) -> np.ndarray:
    """Sobrepõe as bordas em *color* sobre *rgb*."""
    out = rgb.copy().astype(np.float32)
    mask = edges > 30
    for c, v in enumerate(color):
        channel = out[:, :, c]
        channel[mask] = channel[mask] * (1 - alpha) + v * alpha
        out[:, :, c] = channel
    return np.clip(out, 0, 255).astype(np.uint8)


# ── Grid para um frame ────────────────────────────────────────────────────────
def annotate_frame(img_path: Path, out_dir: Path) -> Path:
    """Gera grid [Original | Bordas | Overlay] para um frame."""
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)

    # Escala de cinza
    gray = (
        0.2126 * rgb[:, :, 0].astype(np.float32)
        + 0.7152 * rgb[:, :, 1].astype(np.float32)
        + 0.0722 * rgb[:, :, 2].astype(np.float32)
    ).astype(np.uint8)

    edges   = detect_edges(gray)
    overlay = overlay_edges(rgb, edges)

    # Bordas em RGB (vermelho)
    edges_rgb = np.stack([edges, np.zeros_like(edges), np.zeros_like(edges)], axis=-1)

    # Montar painel horizontal
    panel = np.concatenate([rgb, edges_rgb, overlay], axis=1)

    out_path = out_dir / f"annotated_{img_path.stem}.png"
    Image.fromarray(panel).save(out_path)
    return out_path


# ── Grid multiplos frames ─────────────────────────────────────────────────────
def annotate_grid(
    img_dir: Path,
    out_dir: Path,
    num_frames: int = 9,
    frame_start: int = 1550,
) -> Path:
    """
    Seleciona *num_frames* frames a partir de *frame_start* e monta
    um grid vertical com [Original | Bordas | Overlay] por linha.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(img_dir.glob("frame*.jpg")) + sorted(img_dir.glob("frame*.png"))

    # Filtrar por frame_start
    filtered = [
        p for p in all_imgs
        if int("".join(filter(str.isdigit, p.stem))) >= frame_start
    ]
    if not filtered:
        filtered = all_imgs

    step    = max(1, len(filtered) // num_frames)
    sampled = filtered[::step][:num_frames]

    panels: list[np.ndarray] = []
    for img_path in sampled:
        rgb  = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        gray = (
            0.2126 * rgb[:, :, 0].astype(np.float32)
            + 0.7152 * rgb[:, :, 1].astype(np.float32)
            + 0.0722 * rgb[:, :, 2].astype(np.float32)
        ).astype(np.uint8)
        edges   = detect_edges(gray)
        ov      = overlay_edges(rgb, edges)
        e_rgb   = np.stack(
            [edges, np.zeros_like(edges), np.zeros_like(edges)], axis=-1
        )

        # Redimensionar para 320px de largura por painel (mais manejável)
        h, w = rgb.shape[:2]
        new_w = 320
        new_h = int(h * new_w / w)
        def _resize(img: np.ndarray) -> np.ndarray:
            return np.asarray(
                Image.fromarray(img).resize((new_w, new_h))
            )

        panel = np.concatenate([_resize(rgb), _resize(e_rgb), _resize(ov)], axis=1)
        panels.append(panel)

        console.print(f"  [cyan]✓[/] {img_path.name}")

    if not panels:
        console.print("[red]Nenhum frame encontrado.")
        sys.exit(1)

    grid = np.concatenate(panels, axis=0)
    out  = out_dir / "cracks_annotated_grid.png"
    Image.fromarray(grid).save(out)
    console.print(f"[bold green]Grid salvo → {out}")
    return out


# ── Gráfico de regiões por frame ──────────────────────────────────────────────
def plot_crack_counts(report_json: Path, out_dir: Path) -> Path | None:
    """Plota contagem de regiões de fissura ao longo da sequência."""
    if not report_json.exists():
        console.print(f"[yellow]Report JSON não encontrado: {report_json}")
        return None

    data   = json.loads(report_json.read_text())
    frames = sorted(data.keys())
    counts = [len(data[f]) for f in frames]

    # Eixo X: número do frame
    frame_nums = []
    for f in frames:
        digits = "".join(filter(str.isdigit, f))
        frame_nums.append(int(digits) if digits else 0)

    fig, ax = plt.subplots(figsize=(14, 4), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    ax.tick_params(colors="#94a3b8")

    ax.fill_between(frame_nums, counts, alpha=0.3, color="#38bdf8")
    ax.plot(frame_nums, counts, color="#38bdf8", linewidth=1.2)
    ax.axhline(
        y=np.mean(counts), color="#f59e0b",
        linewidth=1.0, linestyle="--",
        label=f"Média: {np.mean(counts):.1f} regiões/frame",
    )

    ax.set_xlabel("Número do Frame", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Regiões de Fissura", color="#94a3b8", fontsize=9)
    ax.set_title(
        "M05 — Contagem de Regiões de Fissura por Frame\n"
        "(Canny edge detector, aspect ratio ≥ 3)",
        color="#e2e8f0", fontsize=11,
    )
    ax.legend(facecolor="#1e293b", labelcolor="#e2e8f0", fontsize=9)
    fig.tight_layout()

    out = out_dir / "crack_counts_per_frame.png"
    fig.savefig(out, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    console.print(f"[bold green]Gráfico de fissuras salvo → {out}")
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Anotação visual das fissuras detectadas pelo M05."
    )
    parser.add_argument(
        "--num-frames", type=int, default=9,
        help="Frames a incluir no grid (padrão: 9)"
    )
    parser.add_argument(
        "--frame-start", type=int, default=1550,
        help="Frame inicial para amostrar (padrão: 1550)"
    )
    parser.add_argument(
        "--img-dir",  type=Path, default=_IMG_DIR,
    )
    parser.add_argument(
        "--out-dir",  type=Path, default=_OUT_DIR,
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    console.rule("[bold cyan]Anotação Visual — M05 Concreto")

    # Grid de frames anotados
    annotate_grid(
        img_dir=args.img_dir,
        out_dir=args.out_dir,
        num_frames=args.num_frames,
        frame_start=args.frame_start,
    )

    # Gráfico de contagem
    plot_crack_counts(_REPORT_JSON, args.out_dir)

    console.print(f"\n[bold green]✓ Tudo salvo em {args.out_dir}")


if __name__ == "__main__":
    main()
