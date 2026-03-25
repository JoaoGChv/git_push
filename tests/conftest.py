"""
tests/conftest.py
==================
Pytest configuration — automatically injects lightweight stubs for
GPU-dependent packages (pybullet, pxr/USD, torch, nerfstudio, open3d, gsplat)
when the real packages are not installed.

This allows the full test suite to run in any Python 3.10+ environment
without a GPU or CUDA installation.
"""

from __future__ import annotations

import sys
import types


def _is_real(module_name: str) -> bool:
    """Return True if the module is already importable from the real package."""
    try:
        m = __import__(module_name)
        return hasattr(m, "__file__") and m.__file__ is not None
    except ImportError:
        return False


def _inject_stubs() -> None:
    """Register minimal stub modules for all heavy dependencies."""

    # ── pxr / USD ─────────────────────────────────────────────────────────────
    if not _is_real("pxr"):

        class _FakePrim:
            def __init__(self) -> None:
                self._apis: set = set()

            def IsValid(self) -> bool:
                return True

            def HasAPI(self, api: type) -> bool:
                return api in self._apis

            def CreateAttribute(self, *a, **kw) -> "_FakePrim":  # noqa: ANN002
                return self

        class _FakeAttr:
            def Set(self, v):  # noqa: ANN001,ANN201
                return v

        class _FakeAPI:
            def __init__(self, prim: _FakePrim | None = None) -> None:
                self._prim = prim or _FakePrim()

            def CreateMassAttr(self) -> _FakeAttr:
                return _FakeAttr()

            def CreateDensityAttr(self) -> _FakeAttr:
                return _FakeAttr()

            def CreateStaticFrictionAttr(self) -> _FakeAttr:
                return _FakeAttr()

            def CreateDynamicFrictionAttr(self) -> _FakeAttr:
                return _FakeAttr()

            def CreateRestitutionAttr(self) -> _FakeAttr:
                return _FakeAttr()

        class _FakeStage:
            def GetPrimAtPath(self, _path: str) -> _FakePrim:
                return _FakePrim()

        class _FakeStageFactory:
            @staticmethod
            def CreateInMemory() -> _FakeStage:
                return _FakeStage()

        class _FakeMesh:
            def __init__(self, *a) -> None:  # noqa: ANN002
                pass

            def GetPrim(self) -> _FakePrim:
                return _FakePrim()

            @staticmethod
            def Define(_stage: _FakeStage, _path: str) -> "_FakeMesh":
                return _FakeMesh()

        def _make_api_class(name: str) -> type:
            """Factory: creates an API class whose Apply() registers itself on the prim."""

            def _apply(prim: _FakePrim) -> _FakeAPI:
                prim._apis.add(klass)
                return _FakeAPI(prim)

            def _init(self, prim: _FakePrim | None = None) -> None:
                self._prim = prim

            klass = type(name, (), {
                "Apply": staticmethod(_apply),
                "__init__": _init,
            })
            return klass

        # Build sub-modules
        pxr_mod  = types.ModuleType("pxr")
        usd_mod  = types.ModuleType("pxr.Usd")
        geom_mod = types.ModuleType("pxr.UsdGeom")
        phys_mod = types.ModuleType("pxr.UsdPhysics")
        gf_mod   = types.ModuleType("pxr.Gf")
        vt_mod   = types.ModuleType("pxr.Vt")

        usd_mod.Stage = _FakeStageFactory
        geom_mod.Mesh = _FakeMesh
        geom_mod.Xform = _FakeMesh
        geom_mod.SetStageUpAxis   = lambda *a, **kw: None
        geom_mod.SetStageMetersPerUnit = lambda *a, **kw: None
        geom_mod.Tokens = types.SimpleNamespace(z="Z", rightHanded="rightHanded")
        phys_mod.CollisionAPI     = _make_api_class("CollisionAPI")
        phys_mod.MassAPI          = _make_api_class("MassAPI")
        phys_mod.MaterialAPI      = _make_api_class("MaterialAPI")
        phys_mod.MeshCollisionAPI = _make_api_class("MeshCollisionAPI")
        gf_mod.Vec3f = lambda *a: tuple(a)
        vt_mod.Vec3fArray = list

        sys.modules.update({
            "pxr": pxr_mod,
            "pxr.Usd": usd_mod,
            "pxr.UsdGeom": geom_mod,
            "pxr.UsdPhysics": phys_mod,
            "pxr.Gf": gf_mod,
            "pxr.Vt": vt_mod,
        })

    # ── PyBullet ──────────────────────────────────────────────────────────────
    if not _is_real("pybullet"):
        pb = types.ModuleType("pybullet")
        pb.DIRECT = pb.GUI = pb.WORLD_FRAME = pb.LINK_FRAME = 2  # type: ignore[attr-defined]
        pb.GEOM_SPHERE = pb.GEOM_BOX = pb.GEOM_CAPSULE = 2       # type: ignore[attr-defined]
        pb.connect                       = lambda *a, **kw: 0
        pb.disconnect                    = lambda *a: None
        pb.setGravity                    = lambda *a, **kw: None
        pb.setTimeStep                   = lambda *a, **kw: None
        pb.setAdditionalSearchPath       = lambda *a: None
        pb.loadURDF                      = lambda *a, **kw: 0
        pb.changeDynamics                = lambda *a, **kw: None
        pb.createCollisionShape          = lambda *a, **kw: 0
        pb.createMultiBody               = lambda *a, **kw: 1
        pb.applyExternalForce            = lambda *a, **kw: None
        pb.resetBasePositionAndOrientation = lambda *a, **kw: None
        pb.stepSimulation                = lambda *a, **kw: None
        # Simulate a falling object that bounces slightly
        _z: list[float] = [1.0]

        def _fake_pos(body_id: int, *a, **kw) -> tuple:
            _z[0] = max(0.05, _z[0] - 0.02)
            return ([0.0, 0.0, _z[0]], [0.0, 0.0, 0.0, 1.0])

        pb.getBasePositionAndOrientation = _fake_pos
        sys.modules["pybullet"] = pb

        pbd = types.ModuleType("pybullet_data")
        pbd.getDataPath = lambda: "."  # type: ignore[attr-defined]
        sys.modules["pybullet_data"] = pbd

    # ── torch ─────────────────────────────────────────────────────────────────
    if not _is_real("torch"):
        torch_mod = types.ModuleType("torch")
        torch_mod.load   = lambda *a, **kw: {}    # type: ignore[attr-defined]
        torch_mod.zeros  = lambda *a, **kw: None  # type: ignore[attr-defined]
        sys.modules["torch"] = torch_mod

    # ── nerfstudio / gsplat / open3d ─────────────────────────────────────────
    for name in ("nerfstudio", "gsplat", "open3d", "open3d.geometry",
                 "open3d.io", "websocket"):
        if not _is_real(name):
            sys.modules[name] = types.ModuleType(name)


# ── Auto-inject on import ─────────────────────────────────────────────────────
_inject_stubs()
