"""
tests/test_extended.py
=======================
Extended tests for:
  - ConfigLoader (YAML singleton)
  - MeshExporter (pipeline steps)
  - MetricsCollector (adequacy scoring)
  - ReportGenerator (HTML builder)
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# =============================================================================
# Config Loader
# =============================================================================
class TestConfigLoader:
    def test_singleton_identity(self):
        from src.config_loader import _ConfigLoader
        c1 = _ConfigLoader()
        c2 = _ConfigLoader()
        assert c1 is c2

    def test_default_opacity_lr(self):
        from src.config_loader import cfg
        assert cfg.visual.m01_glass.opacity_lr == pytest.approx(0.05)

    def test_default_sh_degree(self):
        from src.config_loader import cfg
        assert cfg.visual.m02_metal.sh_degree == 3

    def test_default_friction_static(self):
        from src.config_loader import cfg
        assert cfg.physics.m08_friction.static_friction == pytest.approx(0.65)

    def test_default_friction_dynamic(self):
        from src.config_loader import cfg
        assert cfg.physics.m08_friction.dynamic_friction == pytest.approx(0.55)

    def test_default_restitution(self):
        from src.config_loader import cfg
        assert cfg.physics.m11_restitution.restitution == pytest.approx(0.10)

    def test_default_density(self):
        from src.config_loader import cfg
        assert cfg.physics.m07_density.density_kg_m3 == pytest.approx(2400.0)

    def test_physics_server_defaults(self):
        from src.config_loader import cfg
        assert cfg.infrastructure.physics_server_port == 6006
        assert cfg.infrastructure.nerfstudio_viewer_port == 7007

    def test_cuda_arch(self):
        from src.config_loader import cfg
        assert cfg.infrastructure.cuda_arch == "8.9"


# =============================================================================
# Mesh Exporter — PLY stub writer
# =============================================================================
class TestMeshExporter:
    def test_write_stub_ply(self, tmp_path):
        from src.visual.mesh_exporter import _write_stub_ply
        ply = tmp_path / "stub.ply"
        _write_stub_ply(ply, n=500)
        assert ply.exists()
        lines = ply.read_text().splitlines()
        # Header: 7 lines, then 500 data lines
        assert lines[0] == "ply"
        assert len(lines) == 7 + 500

    def test_read_obj_basic(self, tmp_path):
        from src.visual.mesh_exporter import _read_obj
        obj_content = (
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 0.0 1.0 0.0\n"
            "f 1 2 3\n"
        )
        obj = tmp_path / "test.obj"
        obj.write_text(obj_content)
        verts, faces = _read_obj(obj)
        assert verts.shape == (3, 3)
        assert faces.shape == (1, 3)
        np.testing.assert_allclose(verts[1], [1.0, 0.0, 0.0])

    def test_pipeline_config_defaults(self):
        from src.visual.mesh_exporter import MeshExportConfig
        cfg = MeshExportConfig()
        assert cfg.poisson_depth == 9
        assert cfg.simplify_target == 50_000
        assert cfg.num_points == 1_000_000


# =============================================================================
# Metrics Collector — Adequacy Scoring
# =============================================================================
class TestMetricsCollector:
    def _make_results(self, statuses: dict[str, str]) -> list[dict]:
        """Build synthetic result dicts from method_key → status mapping."""
        return [{"method": k, "status": v} for k, v in statuses.items()]

    def test_all_pass_gives_100_pct(self, tmp_path):
        from src.reporting.metrics_collector import MetricsCollector, METHOD_MAX_SCORES
        mc = MetricsCollector(history_path=tmp_path / "h.jsonl")
        results = [{"method": k, "status": "PASS"} for k in METHOD_MAX_SCORES]
        scores = mc.compute_adequacy(results)
        assert scores["overall_score_pct"] == pytest.approx(100.0)
        assert scores["visual_score_pct"] == pytest.approx(100.0)
        assert scores["physics_score_pct"] == pytest.approx(100.0)

    def test_all_fail_gives_0_pct(self, tmp_path):
        from src.reporting.metrics_collector import MetricsCollector, METHOD_MAX_SCORES
        mc = MetricsCollector(history_path=tmp_path / "h.jsonl")
        results = [{"method": k, "status": "FAIL"} for k in METHOD_MAX_SCORES]
        scores = mc.compute_adequacy(results)
        assert scores["overall_score_pct"] == pytest.approx(0.0)

    def test_half_pass_gives_50_pct(self, tmp_path):
        from src.reporting.metrics_collector import (
            MetricsCollector, METHOD_MAX_SCORES, VISUAL_METHODS, PHYSICS_METHODS
        )
        mc = MetricsCollector(history_path=tmp_path / "h.jsonl")
        results = []
        for k in METHOD_MAX_SCORES:
            results.append({"method": k, "status": "PASS" if k in VISUAL_METHODS else "FAIL"})
        scores = mc.compute_adequacy(results)
        assert scores["visual_score_pct"] == pytest.approx(100.0)
        assert scores["physics_score_pct"] == pytest.approx(0.0)

    def test_m11_partial_credit(self, tmp_path):
        from src.reporting.metrics_collector import MetricsCollector
        mc = MetricsCollector(history_path=tmp_path / "h.jsonl")
        # Bounce 50% of expected
        result = {
            "method": "M11_Restitution",
            "status": "FAIL",
            "measured_bounce_m": 0.005,
            "analytical_bounce_m": 0.01,
        }
        pts = mc.score_result(result)
        assert 0 < pts < 20.0  # partial credit

    def test_record_run_writes_jsonl(self, tmp_path):
        from src.reporting.metrics_collector import MetricsCollector
        mc = MetricsCollector(history_path=tmp_path / "h.jsonl")
        results = [{"method": "M06_Collision", "status": "PASS"}]
        record = mc.record_run(results, elapsed_s=1.5)
        assert (tmp_path / "h.jsonl").exists()
        history = mc.load_history()
        assert len(history) == 1
        assert history[0]["run_id"] == record.run_id

    def test_score_pass_full_points(self, tmp_path):
        from src.reporting.metrics_collector import MetricsCollector, METHOD_MAX_SCORES
        mc = MetricsCollector(history_path=tmp_path / "h.jsonl")
        for method, max_pts in METHOD_MAX_SCORES.items():
            pts = mc.score_result({"method": method, "status": "PASS"})
            assert pts == pytest.approx(max_pts)


# =============================================================================
# Report Generator — HTML builder
# =============================================================================
class TestReportGenerator:
    def _sample_results(self):
        return [
            {"method": "M01_Glass", "status": "PASS", "opacity_lr": 0.05},
            {"method": "M06_Collision", "status": "PASS", "collision_api_applied": True},
            {"method": "M11_Restitution", "status": "PASS",
             "restitution_coefficient": 0.10,
             "measured_bounce_m": 0.009,
             "analytical_bounce_m": 0.01,
             "drop_height_m": 1.0},
            {"method": "M08_Friction", "status": "FAIL",
             "static_friction_set": 0.65, "dynamic_friction_set": 0.55},
        ]

    def test_builder_produces_html(self):
        from src.reporting.report_generator import ReportBuilder, MethodResult
        results = [MethodResult.from_dict(d) for d in self._sample_results()]
        builder = ReportBuilder(results)
        html = builder.add_summary().add_charts().add_method_details().build()
        assert "<!DOCTYPE html>" in html
        assert "DTVF" in html
        assert "PASS" in html
        assert "FAIL" in html

    def test_builder_write(self, tmp_path):
        from src.reporting.report_generator import ReportBuilder, MethodResult
        results = [MethodResult.from_dict(d) for d in self._sample_results()]
        out = tmp_path / "report.html"
        ReportBuilder(results).add_summary().write(out)
        assert out.exists()
        assert out.stat().st_size > 500

    def test_method_result_from_dict(self):
        from src.reporting.report_generator import MethodResult
        d = {"method": "M07_Density", "status": "PASS", "density_kg_m3": 2400.0}
        r = MethodResult.from_dict(d)
        assert r.method == "M07_Density"
        assert r.status == "PASS"
        assert r.metrics["density_kg_m3"] == 2400.0

    def test_generate_report_end_to_end(self, tmp_path):
        from src.reporting.report_generator import generate_report
        json_path = tmp_path / "report.json"
        html_path = tmp_path / "report.html"
        json_path.write_text(json.dumps(self._sample_results()))
        generate_report(json_path, html_path)
        assert html_path.exists()
        content = html_path.read_text()
        assert "M01_Glass" in content
        assert "M11_Restitution" in content
