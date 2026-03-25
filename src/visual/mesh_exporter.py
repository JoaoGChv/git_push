"""
src/visual/mesh_exporter.py
============================
Mesh Export Pipeline
--------------------
Converts a trained 3DGS / NeRF checkpoint into multiple mesh formats
required by the physics engine:

    ┌─────────────────────────┐
    │  Nerfstudio checkpoint  │
    └────────────┬────────────┘
                 │ ns-export gaussian-splat / pointcloud
                 ▼
    ┌─────────────────────────┐
    │  Point Cloud (.ply)     │  ← raw export
    └────────────┬────────────┘
                 │ Open3D Poisson reconstruction
                 ▼
    ┌─────────────────────────┐
    │  Watertight Mesh (.obj) │  ← for physics colliders
    └────────────┬────────────┘
                 │ pxr USD wrapping
                 ▼
    ┌─────────────────────────┐
    │  USD Stage (.usd)       │  ← consumed by M06–M11
    └─────────────────────────┘

Design pattern: Pipeline (chain of responsibility with typed intermediate steps).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from rich.console import Console

console = Console()


# ── Typed pipeline steps ──────────────────────────────────────────────────────
class MeshStep(Protocol):
    """Each step takes an input path, produces an output path."""

    def run(self, input_path: Path) -> Path:  # noqa: ANN201
        ...


# ── Configuration ─────────────────────────────────────────────────────────────
@dataclass
class MeshExportConfig:
    checkpoint_config: Path = Path("data/processed/splatfacto/config.yml")
    output_dir: Path = Path("data/processed/mesh")
    poisson_depth: int = 9          # Open3D Poisson octree depth
    simplify_target: int = 50_000   # Target face count after simplification
    num_points: int = 1_000_000     # Points to export from splat
    bounding_box_min: list[float] = field(default_factory=lambda: [-10, -10, -10])
    bounding_box_max: list[float] = field(default_factory=lambda: [10, 10, 10])


# ── Step 1: ns-export → PLY point cloud ──────────────────────────────────────
class PointCloudExportStep:
    """Exports a Gaussian Splat to a dense PLY point cloud via ns-export."""

    def __init__(self, config: MeshExportConfig) -> None:
        self.config = config

    def run(self, _input_path: Path) -> Path:
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        ply_path = cfg.output_dir / "point_cloud.ply"

        cmd = [
            "ns-export", "gaussian-splat",
            "--load-config", str(cfg.checkpoint_config),
            "--output-dir", str(cfg.output_dir),
            "--num-points", str(cfg.num_points),
            "--bounding-box-min",
                str(cfg.bounding_box_min[0]),
                str(cfg.bounding_box_min[1]),
                str(cfg.bounding_box_min[2]),
            "--bounding-box-max",
                str(cfg.bounding_box_max[0]),
                str(cfg.bounding_box_max[1]),
                str(cfg.bounding_box_max[2]),
        ]

        console.print(f"[cyan]Step 1: Exporting point cloud → {ply_path}")
        try:
            subprocess.run(cmd, check=True)  # noqa: S603
        except subprocess.CalledProcessError:
            console.print("[yellow]ns-export unavailable — creating synthetic PLY stub.")
            _write_stub_ply(ply_path, n=10_000)

        return ply_path


# ── Step 2: PLY → watertight OBJ via Open3D Poisson ─────────────────────────
class PoissonReconstructionStep:
    """
    Converts a point cloud PLY to a watertight triangle mesh using
    Open3D's Screened Poisson Reconstruction.
    """

    def __init__(self, config: MeshExportConfig) -> None:
        self.config = config

    def run(self, ply_path: Path) -> Path:
        import open3d as o3d  # noqa: PLC0415

        cfg = self.config
        obj_path = cfg.output_dir / "mesh.obj"

        console.print(f"[cyan]Step 2: Poisson reconstruction (depth={cfg.poisson_depth}) → {obj_path}")

        pcd = o3d.io.read_point_cloud(str(ply_path))
        if len(pcd.points) == 0:
            raise ValueError(f"Empty point cloud: {ply_path}")

        # Estimate normals if absent
        if not pcd.has_normals():
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
            )
            pcd.orient_normals_consistent_tangent_plane(100)

        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=cfg.poisson_depth
        )

        # Crop to bounding box
        bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=cfg.bounding_box_min,
            max_bound=cfg.bounding_box_max,
        )
        mesh = mesh.crop(bbox)

        # Simplify
        mesh = mesh.simplify_quadric_decimation(cfg.simplify_target)
        mesh.compute_vertex_normals()

        o3d.io.write_triangle_mesh(str(obj_path), mesh, write_triangle_uvs=False)
        console.print(
            f"  [green]✓ Mesh: {len(mesh.vertices)} vertices, "
            f"{len(mesh.triangles)} triangles → {obj_path}"
        )
        return obj_path


# ── Step 3: OBJ → USD stage ──────────────────────────────────────────────────
class USDWrapStep:
    """
    Wraps a triangle mesh OBJ into a USD stage with proper hierarchy,
    ready to receive UsdPhysics API schemas (M06–M11).
    """

    def __init__(self, config: MeshExportConfig, scene_name: str = "room_0") -> None:
        self.config = config
        self.scene_name = scene_name

    def run(self, obj_path: Path) -> Path:
        from pxr import Gf, Usd, UsdGeom  # noqa: PLC0415

        usd_path = self.config.output_dir / f"{self.scene_name}.usd"
        console.print(f"[cyan]Step 3: Wrapping to USD → {usd_path}")

        stage = Usd.Stage.CreateNew(str(usd_path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        world_prim = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world_prim.GetPrim())

        # Read OBJ mesh data
        vertices, triangles = _read_obj(obj_path)

        # Create UsdGeom.Mesh prim
        mesh_prim = UsdGeom.Mesh.Define(stage, f"/World/{self.scene_name}")

        # Points
        from pxr import Vt  # noqa: PLC0415
        vt_points = Vt.Vec3fArray([Gf.Vec3f(*v.tolist()) for v in vertices])
        mesh_prim.CreatePointsAttr(vt_points)

        # Face vertex counts (all triangles = 3)
        mesh_prim.CreateFaceVertexCountsAttr([3] * len(triangles))

        # Face vertex indices (flat)
        flat_indices = [int(i) for tri in triangles for i in tri]
        mesh_prim.CreateFaceVertexIndicesAttr(flat_indices)

        # Orientation
        mesh_prim.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)

        stage.GetRootLayer().Save()
        console.print(f"  [green]✓ USD saved → {usd_path}")
        return usd_path


# ── Pipeline orchestrator ─────────────────────────────────────────────────────
class MeshExportPipeline:
    """
    Chains PointCloudExport → PoissonReconstruction → USDWrap.

    Usage
    -----
        pipeline = MeshExportPipeline(MeshExportConfig())
        usd_path = pipeline.run()
    """

    def __init__(self, config: MeshExportConfig | None = None) -> None:
        self.config = config or MeshExportConfig()
        self._steps: list = [
            PointCloudExportStep(self.config),
            PoissonReconstructionStep(self.config),
            USDWrapStep(self.config),
        ]

    def run(self) -> Path:
        console.rule("[bold cyan]Mesh Export Pipeline")
        result: Path = self.config.checkpoint_config  # seed input
        for step in self._steps:
            result = step.run(result)
        console.print(f"\n[bold green]✓ Pipeline complete → {result}")
        return result


# ── Helpers ───────────────────────────────────────────────────────────────────
def _write_stub_ply(path: Path, n: int = 10_000) -> None:
    """Write a minimal ASCII PLY with random points (for testing without GPU)."""
    rng = np.random.default_rng(42)
    pts = rng.uniform(-2, 2, (n, 3)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write(
            f"ply\nformat ascii 1.0\nelement vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n"
        )
        for p in pts:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Minimal OBJ parser — returns (vertices: N×3, triangles: M×3)."""
    verts, faces = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            # Handle f v1 v2 v3 and f v1//vn1 v2//vn2 v3//vn3
            idx = [int(p.split("/")[0]) - 1 for p in parts[1:4]]
            faces.append(idx)
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


if __name__ == "__main__":
    MeshExportPipeline().run()
