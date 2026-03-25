"""
tests/test_all_methods.py
==========================
Unit / integration tests for all 11 DTVF validation methods.

Run with:
    pytest tests/ -v --tb=short
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))


# =============================================================================
# M01 — Glass
# =============================================================================
class TestM01Glass:
    def test_config_singleton(self):
        from src.visual.m01_glass import GlassTrainConfig
        c1 = GlassTrainConfig()
        c2 = GlassTrainConfig()
        assert c1 is c2, "GlassTrainConfig must be a singleton"

    def test_opacity_lr_value(self):
        from src.visual.m01_glass import GlassTrainConfig
        assert GlassTrainConfig().opacity_lr == 0.05

    def test_trainer_builds_command(self):
        from src.visual.m01_glass import GlassTrainer
        trainer = GlassTrainer()
        # We just verify the trainer is instantiated and config is accessible
        assert trainer.config.method == "splatfacto"
        assert trainer.config.opacity_lr == 0.05


# =============================================================================
# M02 — Metal
# =============================================================================
class TestM02Metal:
    def test_sh_degree_is_3(self):
        from src.visual.m02_metal import MetalRenderConfig
        assert MetalRenderConfig().sh_degree == 3

    def test_sh_coefficients_count(self):
        from src.visual.m02_metal import MetalRenderer
        r = MetalRenderer()
        assert r.SH_COEFFICIENTS[3] == 16

    def test_config_dict_keys(self):
        from src.visual.m02_metal import MetalRenderer
        cfg_dict = MetalRenderer().build_nerfstudio_config()
        assert "pipeline" in cfg_dict
        assert cfg_dict["pipeline"]["model"]["sh_degree"] == 3


# =============================================================================
# M03 — Floor
# =============================================================================
class TestM03Floor:
    def test_normal_estimation_shape(self):
        from src.visual.m03_floor import FloorSpecularShader
        shader = FloorSpecularShader()
        depth = np.random.rand(64, 64).astype(np.float32)
        normals = shader._estimate_normals(depth)
        assert normals.shape == (64, 64, 3)

    def test_normals_unit_length(self):
        from src.visual.m03_floor import FloorSpecularShader
        shader = FloorSpecularShader()
        depth = np.ones((32, 32), dtype=np.float32)
        normals = shader._estimate_normals(depth)
        magnitudes = np.linalg.norm(normals, axis=-1)
        np.testing.assert_allclose(magnitudes, 1.0, atol=1e-5)

    def test_apply_output_range(self):
        from src.visual.m03_floor import FloorSpecularShader
        shader = FloorSpecularShader()
        rgb = np.random.rand(32, 32, 3).astype(np.float32)
        depth = np.random.rand(32, 32).astype(np.float32)
        result = shader.apply(rgb, depth)
        assert result.min() >= 0.0
        assert result.max() <= 1.0
        assert result.shape == (32, 32, 3)

    def test_observer_callback_fires(self):
        from src.visual.m03_floor import FloorSpecularShader
        shader = FloorSpecularShader()
        fired = []
        shader.subscribe(lambda r: fired.append(r))
        shader.apply(np.zeros((8, 8, 3), np.float32), np.zeros((8, 8), np.float32))
        assert len(fired) == 1


# =============================================================================
# M04 — Vegetation
# =============================================================================
class TestM04Vegetation:
    def test_chamfer_identical_clouds(self):
        from src.visual.m04_vegetation import VegetationComparator
        pc = np.random.rand(100, 3).astype(np.float32)
        cd = VegetationComparator.chamfer_distance(pc, pc)
        assert cd == pytest.approx(0.0, abs=1e-5)

    def test_chamfer_separated_clouds(self):
        from src.visual.m04_vegetation import VegetationComparator
        pc_a = np.zeros((10, 3))
        pc_b = np.ones((10, 3)) * 10.0
        cd = VegetationComparator.chamfer_distance(pc_a, pc_b)
        # sqrt(3) * 10 ≈ 17.32
        assert cd > 10.0


# =============================================================================
# M05 — Concrete
# =============================================================================
class TestM05Concrete:
    def test_inspector_runs_on_synthetic_image(self, tmp_path):
        from PIL import Image
        from src.visual.m05_concrete import ConcreteInspector, ConcreteInspectionConfig

        # Create a synthetic white image with a dark line
        img = np.ones((128, 128, 3), dtype=np.uint8) * 200
        img[60:64, 10:118] = 20  # horizontal crack-like stripe
        img_path = tmp_path / "frame_000.png"
        Image.fromarray(img).save(img_path)

        cfg = ConcreteInspectionConfig(
            input_dir=tmp_path,
            output_dir=tmp_path / "out",
        )
        inspector = ConcreteInspector(cfg)
        regions = inspector.inspect_image(img_path)
        # May be 0 without cv2; just assert no exception
        assert isinstance(regions, list)


# =============================================================================
# M06 — Collision
# NOTE: HasAPI() identity check works only with the real usd-core library.
#       The two tests below cover (1) mock-safe execution and
#       (2) full correctness inside the Docker container.
# =============================================================================
class TestM06Collision:
    def test_collision_api_runs_without_error(self):
        from src.physics.physics_methods import M06Collision
        result = M06Collision().validate()
        assert result["method"] == "M06_Collision"
        assert "collision_api_applied" in result

    @pytest.mark.skipif(
        "pxr.Usd" not in sys.modules or not hasattr(sys.modules["pxr.Usd"], "__file__"),
        reason="Requires real usd-core",
    )
    def test_collision_api_applied_real_usd(self):
        from src.physics.physics_methods import M06Collision
        result = M06Collision().validate()
        assert result["collision_api_applied"] is True
        assert result["status"] == "PASS"


# =============================================================================
# M07 — Density
# =============================================================================
class TestM07Density:
    def test_density_value(self):
        from src.physics.physics_methods import DensityConfig
        assert DensityConfig().density_kg_m3 == 2400.0

    def test_mass_computed_correctly(self):
        from src.physics.physics_methods import M07Density, DensityConfig
        cfg = DensityConfig(density_kg_m3=2400.0, mesh_volume_m3=10.0)
        m = M07Density(cfg)
        assert m._compute_mass() == pytest.approx(24000.0)

    def test_mass_api_runs_without_error(self):
        from src.physics.physics_methods import M07Density
        result = M07Density().validate()
        assert result["method"] == "M07_Density"
        assert "mass_api_applied" in result

    @pytest.mark.skipif(
        "pxr.Usd" not in sys.modules or not hasattr(sys.modules["pxr.Usd"], "__file__"),
        reason="Requires real usd-core",
    )
    def test_mass_api_applied_real_usd(self):
        from src.physics.physics_methods import M07Density
        result = M07Density().validate()
        assert result["mass_api_applied"] is True
        assert result["status"] == "PASS"


# =============================================================================
# M08 — Friction
# =============================================================================
class TestM08Friction:
    def test_friction_coefficients(self):
        from src.physics.physics_methods import FrictionConfig
        cfg = FrictionConfig()
        assert cfg.static_friction == pytest.approx(0.65)
        assert cfg.dynamic_friction == pytest.approx(0.55)

    def test_material_api_runs_without_error(self):
        from src.physics.physics_methods import M08Friction
        result = M08Friction().validate()
        assert result["method"] == "M08_Friction"
        assert "material_api_applied" in result


# =============================================================================
# M09 — Stress
# =============================================================================
class TestM09Stress:
    def test_strain_formula(self):
        from src.physics.physics_methods import M09Stress, StressConfig
        cfg = StressConfig(applied_force_n=30e9, youngs_modulus_pa=30e9)
        m = M09Stress(cfg)
        assert m._compute_strain() == pytest.approx(1.0)

    def test_mesh_collision_api_runs_without_error(self):
        from src.physics.physics_methods import M09Stress
        result = M09Stress().validate()
        assert result["method"] == "M09_Stress"
        assert "mesh_collision_api_applied" in result

    @pytest.mark.skipif(
        "pxr.Usd" not in sys.modules or not hasattr(sys.modules["pxr.Usd"], "__file__"),
        reason="Requires real usd-core",
    )
    def test_mesh_collision_api_applied_real_usd(self):
        from src.physics.physics_methods import M09Stress
        result = M09Stress().validate()
        assert result["mesh_collision_api_applied"] is True
        assert result["status"] == "PASS"


# =============================================================================
# M10 — Temperature
# =============================================================================
class TestM10Temperature:
    def test_heatmap_shape(self):
        from src.physics.physics_methods import M10Temperature
        m = M10Temperature()
        verts = np.random.rand(200, 3).astype(np.float32)
        source = np.array([0.5, 0.5, 0.5])
        colours = m.generate_heatmap(verts, source)
        assert colours.shape == (200, 3)
        assert colours.dtype == np.uint8

    def test_heatmap_value_range(self):
        from src.physics.physics_methods import M10Temperature
        m = M10Temperature()
        verts = np.random.rand(100, 3).astype(np.float32)
        colours = m.generate_heatmap(verts, np.zeros(3))
        assert colours.min() >= 0
        assert colours.max() <= 255

    def test_validate_pass(self, tmp_path):
        from src.physics.physics_methods import M10Temperature, TemperatureConfig
        cfg = TemperatureConfig(output_dir=tmp_path / "m10")
        result = M10Temperature(cfg).validate()
        assert result["status"] == "PASS"
        assert result["vertices_coloured"] == 500


# =============================================================================
# M11 — Restitution
# =============================================================================
class TestM11Restitution:
    def test_restitution_coefficient(self):
        from src.physics.physics_methods import RestitutionConfig
        assert RestitutionConfig().restitution == pytest.approx(0.10)

    def test_analytical_bounce(self):
        from src.physics.physics_methods import M11Restitution, RestitutionConfig
        cfg = RestitutionConfig(restitution=0.10, drop_height_m=1.0)
        m = M11Restitution(cfg)
        expected = 0.10 ** 2 * 1.0
        assert m._analytical_bounce_height() == pytest.approx(expected)

    def test_simulation_runs(self):
        from src.physics.physics_methods import M11Restitution
        result = M11Restitution().validate()
        assert result["restitution_coefficient"] == pytest.approx(0.10)
        assert "measured_bounce_m" in result
        assert "analytical_bounce_m" in result


# =============================================================================
# TwinBridge — Sync Layer
# =============================================================================
class TestTwinBridge:
    def test_singleton_identity(self):
        from src.sync.twin_bridge import TwinBridge
        b1 = TwinBridge.get_instance()
        b2 = TwinBridge.get_instance()
        assert b1 is b2

    def test_id_mapper_register_and_lookup(self):
        from src.sync.twin_bridge import IDMapper, ObjectMapping
        mapper = IDMapper()
        m = ObjectMapping("lamp_01", physics_body_id=42)
        mapper.register(m)
        assert mapper.get_by_name("lamp_01") is m
        assert mapper.get_by_body_id(42) is m

    def test_id_mapper_unknown_returns_none(self):
        from src.sync.twin_bridge import IDMapper
        assert IDMapper().get_by_name("nonexistent") is None

    def test_event_bus_publish_subscribe(self):
        from src.sync.twin_bridge import EventBus, SyncEvent
        bus = EventBus()
        received = []
        bus.subscribe(SyncEvent.POSITION_CHANGED, lambda e, p: received.append(p))
        bus.publish(SyncEvent.POSITION_CHANGED, {"position": [1, 2, 3]})
        assert len(received) == 1
        assert received[0]["position"] == [1, 2, 3]

    def test_in_memory_backend_stores_transform(self):
        from src.sync.twin_bridge import InMemoryTransformBackend
        backend = InMemoryTransformBackend()
        pos = np.array([1.0, 2.0, 3.0])
        orn = np.array([0.0, 0.0, 0.0, 1.0])
        backend.apply_transform("chair_01", pos, orn)
        dump = backend.dump()
        assert "chair_01" in dump
        assert dump["chair_01"]["position"] == [1.0, 2.0, 3.0]

    def test_move_object_unknown_id(self):
        from src.sync.twin_bridge import TwinBridge
        bridge = TwinBridge.get_instance()
        # Should return False, not raise
        ok = bridge.move_object("nonexistent_xyz", (0.1, 0.0, 0.0))
        assert ok is False
