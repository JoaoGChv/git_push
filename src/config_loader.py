"""
src/config_loader.py
=====================
Singleton configuration loader.
Reads ``configs/dtvf_config.yaml`` once and exposes typed sub-sections
to all framework modules, eliminating duplicated hardcoded values.

Usage
-----
    from src.config_loader import cfg

    print(cfg.visual.m01_glass.opacity_lr)   # 0.05
    print(cfg.physics.m08_friction.static_friction)  # 0.65
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# PyYAML is a lightweight dep; fall back to manual parse if missing
try:
    import yaml as _yaml

    def _load_yaml(path: Path) -> dict:
        with path.open() as fh:
            return _yaml.safe_load(fh)

except ImportError:
    import json as _json  # type: ignore[assignment]

    def _load_yaml(path: Path) -> dict:  # type: ignore[misc]
        # Minimal YAML fallback: try JSON (won't parse real YAML comments)
        return _json.loads(path.read_text())


# ── Typed config nodes ────────────────────────────────────────────────────────

@dataclass
class M01Config:
    opacity_lr: float = 0.05
    densify_grad_thresh: float = 0.0002


@dataclass
class M02Config:
    sh_degree: int = 3


@dataclass
class M03Config:
    specular_exponent: float = 32.0
    wetness_factor: float = 0.45
    light_direction: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.5])


@dataclass
class M04Config:
    nerf_method: str = "nerfacto"
    splat_method: str = "splatfacto"
    max_num_iterations: int = 20_000


@dataclass
class M05Config:
    render_width: int = 2048
    render_height: int = 2048
    canny_threshold_low: float = 50.0
    canny_threshold_high: float = 150.0
    min_crack_aspect_ratio: float = 3.0


@dataclass
class VisualConfig:
    method: str = "splatfacto"
    max_num_iterations: int = 30_000
    sh_degree: int = 3
    m01_glass: M01Config = field(default_factory=M01Config)
    m02_metal: M02Config = field(default_factory=M02Config)
    m03_floor: M03Config = field(default_factory=M03Config)
    m04_vegetation: M04Config = field(default_factory=M04Config)
    m05_concrete: M05Config = field(default_factory=M05Config)


@dataclass
class M07Config:
    density_kg_m3: float = 2400.0


@dataclass
class M08Config:
    static_friction: float = 0.65
    dynamic_friction: float = 0.55


@dataclass
class M09Config:
    youngs_modulus_pa: float = 30e9
    poisson_ratio: float = 0.20


@dataclass
class M10Config:
    temperature_min_c: float = 15.0
    temperature_max_c: float = 80.0


@dataclass
class M11Config:
    restitution: float = 0.10
    drop_height_m: float = 1.0
    sim_steps: int = 500


@dataclass
class PhysicsConfig:
    gravity: list[float] = field(default_factory=lambda: [0.0, 0.0, -9.81])
    time_step: float = 1 / 240
    m07_density: M07Config = field(default_factory=M07Config)
    m08_friction: M08Config = field(default_factory=M08Config)
    m09_stress: M09Config = field(default_factory=M09Config)
    m10_temperature: M10Config = field(default_factory=M10Config)
    m11_restitution: M11Config = field(default_factory=M11Config)


@dataclass
class InfraConfig:
    cuda_arch: str = "8.9"
    torch_cuda_arch_list: str = "8.9"
    physics_server_host: str = "localhost"
    physics_server_port: int = 6006
    nerfstudio_viewer_port: int = 7007
    sync_fps: float = 30.0


@dataclass
class PathsConfig:
    raw_data: Path = Path("data/raw/replica/room_0")
    processed_data: Path = Path("data/processed")
    checkpoints: Path = Path("data/processed/checkpoints")


@dataclass
class FrameworkConfig:
    project_name: str = "dtvf"
    version: str = "0.1.0"
    scene: str = "room_0"
    dataset: str = "replica"
    paths: PathsConfig = field(default_factory=PathsConfig)
    infrastructure: InfraConfig = field(default_factory=InfraConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)


# ── Singleton loader ──────────────────────────────────────────────────────────

class _ConfigLoader:
    """Thread-safe singleton that loads the YAML config once."""

    _instance: "_ConfigLoader | None" = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "_ConfigLoader":
        with cls._lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                cls._instance = obj
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_loaded"):
            return
        self._loaded = True
        self._config: FrameworkConfig = self._parse()

    # ── private ───────────────────────────────────────────────────────────────
    @staticmethod
    def _nested_get(d: dict, *keys: str, default: Any = None) -> Any:
        for k in keys:
            if not isinstance(d, dict):
                return default
            d = d.get(k, {})
        return d if d != {} else default

    def _parse(self) -> FrameworkConfig:
        yaml_path = Path(__file__).parent.parent / "configs" / "dtvf_config.yaml"
        raw: dict = {}
        if yaml_path.exists():
            raw = _load_yaml(yaml_path) or {}

        vis = raw.get("visual", {})
        phy = raw.get("physics", {})
        inf = raw.get("infrastructure", {})
        pth = raw.get("paths", {})
        prj = raw.get("project", {})

        return FrameworkConfig(
            project_name=prj.get("name", "dtvf"),
            version=prj.get("version", "0.1.0"),
            scene=prj.get("scene", "room_0"),
            dataset=prj.get("dataset", "replica"),
            paths=PathsConfig(
                raw_data=Path(pth.get("raw_data", "data/raw/replica/room_0")),
                processed_data=Path(pth.get("processed_data", "data/processed")),
                checkpoints=Path(pth.get("checkpoints", "data/processed/checkpoints")),
            ),
            infrastructure=InfraConfig(
                cuda_arch=inf.get("cuda_arch", "8.9"),
                torch_cuda_arch_list=inf.get("torch_cuda_arch_list", "8.9"),
                physics_server_host=inf.get("physics_server_host", "localhost"),
                physics_server_port=int(inf.get("physics_server_port", 6006)),
                nerfstudio_viewer_port=int(inf.get("nerfstudio_viewer_port", 7007)),
                sync_fps=float(inf.get("sync_fps", 30.0)),
            ),
            visual=VisualConfig(
                method=vis.get("method", "splatfacto"),
                max_num_iterations=int(vis.get("max_num_iterations", 30_000)),
                sh_degree=int(vis.get("sh_degree", 3)),
                m01_glass=M01Config(
                    opacity_lr=float(self._nested_get(vis, "m01_glass", "opacity_lr", default=0.05)),
                    densify_grad_thresh=float(self._nested_get(vis, "m01_glass", "densify_grad_thresh", default=0.0002)),
                ),
                m02_metal=M02Config(
                    sh_degree=int(self._nested_get(vis, "m02_metal", "sh_degree", default=3)),
                ),
                m03_floor=M03Config(
                    specular_exponent=float(self._nested_get(vis, "m03_floor", "specular_exponent", default=32.0)),
                    wetness_factor=float(self._nested_get(vis, "m03_floor", "wetness_factor", default=0.45)),
                    light_direction=self._nested_get(vis, "m03_floor", "light_direction", default=[0.0, 1.0, 0.5]),
                ),
                m04_vegetation=M04Config(
                    nerf_method=self._nested_get(vis, "m04_vegetation", "nerf_method", default="nerfacto"),
                    splat_method=self._nested_get(vis, "m04_vegetation", "splat_method", default="splatfacto"),
                    max_num_iterations=int(self._nested_get(vis, "m04_vegetation", "max_num_iterations", default=20_000)),
                ),
                m05_concrete=M05Config(
                    render_width=int(self._nested_get(vis, "m05_concrete", "render_width", default=2048)),
                    render_height=int(self._nested_get(vis, "m05_concrete", "render_height", default=2048)),
                    canny_threshold_low=float(self._nested_get(vis, "m05_concrete", "canny_threshold_low", default=50.0)),
                    canny_threshold_high=float(self._nested_get(vis, "m05_concrete", "canny_threshold_high", default=150.0)),
                    min_crack_aspect_ratio=float(self._nested_get(vis, "m05_concrete", "min_crack_aspect_ratio", default=3.0)),
                ),
            ),
            physics=PhysicsConfig(
                gravity=phy.get("gravity", [0.0, 0.0, -9.81]),
                time_step=float(phy.get("time_step", 1 / 240)),
                m07_density=M07Config(
                    density_kg_m3=float(self._nested_get(phy, "m07_density", "density_kg_m3", default=2400.0)),
                ),
                m08_friction=M08Config(
                    static_friction=float(self._nested_get(phy, "m08_friction", "static_friction", default=0.65)),
                    dynamic_friction=float(self._nested_get(phy, "m08_friction", "dynamic_friction", default=0.55)),
                ),
                m09_stress=M09Config(
                    youngs_modulus_pa=float(self._nested_get(phy, "m09_stress", "youngs_modulus_pa", default=30e9)),
                    poisson_ratio=float(self._nested_get(phy, "m09_stress", "poisson_ratio", default=0.20)),
                ),
                m10_temperature=M10Config(
                    temperature_min_c=float(self._nested_get(phy, "m10_temperature", "temperature_min_c", default=15.0)),
                    temperature_max_c=float(self._nested_get(phy, "m10_temperature", "temperature_max_c", default=80.0)),
                ),
                m11_restitution=M11Config(
                    restitution=float(self._nested_get(phy, "m11_restitution", "restitution", default=0.10)),
                    drop_height_m=float(self._nested_get(phy, "m11_restitution", "drop_height_m", default=1.0)),
                    sim_steps=int(self._nested_get(phy, "m11_restitution", "sim_steps", default=500)),
                ),
            ),
        )

    # ── public ────────────────────────────────────────────────────────────────
    @property
    def config(self) -> FrameworkConfig:
        return self._config


# ── Module-level singleton ────────────────────────────────────────────────────
cfg: FrameworkConfig = _ConfigLoader().config

__all__ = ["cfg", "FrameworkConfig"]
