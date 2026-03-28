#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.reporting.matrix_builder import MatrixBuilder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Constrói a Matriz Comparativa DTVF."
    )
    parser.add_argument(
        "--nerf-config", type=Path, default=None,
        help="Caminho explícito para config.yml do nerfacto. "
             "Se omitido, busca automaticamente em data/processed/m04_vegetation/.",
    )
    parser.add_argument(
        "--splat-ply", type=Path, default=None,
        help="Caminho para o splat.ply do splatfacto (opcional).",
    )
    parser.add_argument(
        "--report", type=Path,
        default=Path("data/processed/validation_report.json"),
        help="JSON de validação a ser atualizado.",
    )
    args = parser.parse_args()

    builder = MatrixBuilder(
        nerf_config=args.nerf_config,
        splat_ply=args.splat_ply,
        report_path=args.report,
    )

    matrices = builder.build()
    builder.print_matrix(matrices)
    builder.inject_into_report()


if __name__ == "__main__":
    main()
