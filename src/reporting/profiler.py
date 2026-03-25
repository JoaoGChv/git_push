from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ── Diretório de logs ─────────────────────────────────────────────────────────
_LOG_DIR = Path("data/processed/logs")


def _ensure_log_dir() -> None:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


# ── Logger legível por humanos ────────────────────────────────────────────────
def _get_file_logger() -> logging.Logger:
    """
    Retorna (ou cria) um logger que escreve em profiler.log.
    Usa um handler único para evitar duplicação entre chamadas.
    """
    logger = logging.getLogger("dtvf.profiler")
    if logger.handlers:
        return logger

    _ensure_log_dir()
    logger.setLevel(logging.DEBUG)

    # Handler para arquivo
    fh = logging.FileHandler(_LOG_DIR / "profiler.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(fh)

    # Handler para console (sem duplicar o Rich já existente)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    return logger


# ── Modelo de dados ───────────────────────────────────────────────────────────
@dataclass
class CostRecord:
    method: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    elapsed_s: float = 0.0
    ram_delta_mb: float = 0.0
    gpu_vram_peak_mb: float = 0.0
    gpu_available: bool = False
    status: str = "UNKNOWN"       # preenchido após o bloco with
    error: str = ""               # preenchido em caso de exceção

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "elapsed_s": round(self.elapsed_s, 2),
            "ram_delta_mb": round(self.ram_delta_mb, 2),
        }
        if self.gpu_available:
            d["gpu_vram_peak_mb"] = round(self.gpu_vram_peak_mb, 2)
        return d

    def to_log_dict(self) -> dict[str, Any]:
        """Versão completa para persistência em JSONL."""
        return {
            "method":           self.method,
            "timestamp":        self.timestamp,
            "status":           self.status,
            "elapsed_s":        round(self.elapsed_s, 2),
            "ram_delta_mb":     round(self.ram_delta_mb, 2),
            "gpu_vram_peak_mb": round(self.gpu_vram_peak_mb, 2) if self.gpu_available else None,
            "gpu_available":    self.gpu_available,
            "error":            self.error or None,
        }


# ── Persistência ──────────────────────────────────────────────────────────────
class ProfilerLogger:
    """
    Responsável exclusivamente por salvar os registros de custo em disco.

    Formatos
    --------
    JSONL  → uma linha JSON por execução, ideal para análise posterior
    LOG    → formato legível, com timestamp e nível de log
    """

    _JSONL_PATH = _LOG_DIR / "profiler.jsonl"
    _LOG_PATH   = _LOG_DIR / "profiler.log"

    @classmethod
    def save(cls, record: CostRecord) -> None:
        """Persiste o CostRecord nos dois formatos."""
        _ensure_log_dir()
        cls._write_jsonl(record)
        cls._write_log(record)

    @classmethod
    def _write_jsonl(cls, record: CostRecord) -> None:
        with cls._JSONL_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_log_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def _write_log(cls, record: CostRecord) -> None:
        logger = _get_file_logger()
        gpu_info = (
            f"VRAM={record.gpu_vram_peak_mb:.1f} MB"
            if record.gpu_available
            else "GPU=N/A"
        )
        msg = (
            f"[{record.method}] "
            f"status={record.status} | "
            f"time={record.elapsed_s:.2f}s | "
            f"RAM={record.ram_delta_mb:.1f} MB | "
            f"{gpu_info}"
        )
        if record.status == "PASS":
            logger.info(msg)
        elif record.status == "FAIL":
            logger.error(msg + (f" | error={record.error}" if record.error else ""))
        else:
            logger.warning(msg)

    @classmethod
    def load_history(cls) -> list[dict[str, Any]]:
        """Carrega todo o histórico do JSONL para análise."""
        if not cls._JSONL_PATH.exists():
            return []
        records = []
        for line in cls._JSONL_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    @classmethod
    def print_summary(cls) -> None:
        """Imprime uma tabela resumida do histórico no terminal."""
        from rich.console import Console  # noqa: PLC0415
        from rich.table import Table      # noqa: PLC0415

        records = cls.load_history()
        if not records:
            Console().print("[yellow]Nenhum log encontrado em profiler.jsonl")
            return

        table = Table(title="Histórico de Custo Computacional — DTVF")
        table.add_column("Timestamp",      style="dim",    min_width=19)
        table.add_column("Método",         style="cyan",   min_width=18)
        table.add_column("Status",                         min_width=6)
        table.add_column("Tempo (s)",      justify="right")
        table.add_column("RAM Δ (MB)",     justify="right")
        table.add_column("VRAM pico (MB)", justify="right")

        for r in records[-30:]:   # últimas 30 execuções
            status  = r.get("status", "?")
            colour  = "green" if status == "PASS" else "red" if status == "FAIL" else "yellow"
            vram    = str(r["gpu_vram_peak_mb"]) if r.get("gpu_vram_peak_mb") else "—"
            table.add_row(
                r.get("timestamp", "")[:19],
                r.get("method", "?"),
                f"[{colour}]{status}[/{colour}]",
                str(r.get("elapsed_s", "?")),
                str(r.get("ram_delta_mb", "?")),
                vram,
            )

        Console().print(table)


# ── Context Manager principal ─────────────────────────────────────────────────
class ComputationalProfiler:
    """
    Context manager que envolve qualquer bloco de código e coleta:
      - Tempo de execução (segundos)
      - Delta de RAM do sistema (MB)
      - Pico de VRAM da GPU (MB) — só se torch.cuda disponível

    Ao sair do bloco (mesmo em caso de exceção), persiste automaticamente
    o registro nos arquivos de log.

    Parâmetros
    ----------
    method_name : str
        Identificador do método (ex: "M01_Glass").
    save_logs : bool
        Se True (padrão), salva em disco ao finalizar.

    Exemplo
    -------
        with ComputationalProfiler("M04_Vegetation") as prof:
            result = VegetationComparator().run_comparison()
            result["status"] = "PASS"

        prof.finalize(status=result["status"])
        result["computational_cost"] = prof.cost.to_dict()
    """

    def __init__(self, method_name: str, save_logs: bool = True) -> None:
        self.method_name = method_name
        self.save_logs   = save_logs
        self.cost        = CostRecord(method=method_name)
        self._t0: float  = 0.0
        self._ram_before: int = 0
        self._exception: BaseException | None = None

    def __enter__(self) -> "ComputationalProfiler":
        if _HAS_TORCH and torch.cuda.is_available():
            self.cost.gpu_available = True
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        self._ram_before = psutil.virtual_memory().used
        self._t0         = time.monotonic()
        return self

    def __exit__(
        self,
        exc_type: type | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        # Medir sempre, mesmo em caso de exceção
        self.cost.elapsed_s    = time.monotonic() - self._t0
        ram_after              = psutil.virtual_memory().used
        self.cost.ram_delta_mb = max(0.0, (ram_after - self._ram_before) / (1024 ** 2))

        if self.cost.gpu_available:
            self.cost.gpu_vram_peak_mb = (
                torch.cuda.max_memory_allocated() / (1024 ** 2)
            )

        # Capturar exceção para o log
        if exc_val is not None:
            self._exception    = exc_val
            self.cost.status   = "FAIL"
            self.cost.error    = str(exc_val)
        # status=UNKNOWN até que finalize() seja chamado explicitamente

        if self.save_logs:
            ProfilerLogger.save(self.cost)

        # Não suprime a exceção
        return False

    def finalize(self, status: str) -> None:
        """
        Atualiza o status final (PASS/FAIL) e regrava o log.
        Deve ser chamado após o bloco `with`, quando o status já é conhecido.
        """
        self.cost.status = status
        if self.save_logs:
            ProfilerLogger.save(self.cost)
