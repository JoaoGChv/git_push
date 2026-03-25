# =============================================================================
# DTVF Framework — Makefile
# Provides ergonomic shortcuts for all common developer tasks.
# =============================================================================

SHELL := /bin/bash
COMPOSE := docker compose
SRC := src
TESTS := tests

# ── Colours ───────────────────────────────────────────────────────────────────
CYAN  := \033[1;36m
GREEN := \033[1;32m
RESET := \033[0m

.PHONY: help setup build up down shell \
        download train-glass train-metal \
        export-mesh \
        validate validate-physics validate-visual \
        report trend \
        move query list step \
        test lint \
        clean

# ── Default target ────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "$(CYAN)DTVF Framework — Available Targets$(RESET)"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  $(GREEN)setup$(RESET)              Bootstrap host (Docker + NVIDIA CTK)"
	@echo "  $(GREEN)build$(RESET)              Build Docker image"
	@echo "  $(GREEN)up$(RESET)                 Start main container (detached)"
	@echo "  $(GREEN)down$(RESET)               Stop all containers"
	@echo "  $(GREEN)shell$(RESET)              Open bash inside dtvf container"
	@echo ""
	@echo "  $(GREEN)download$(RESET)           Download Replica room_0 dataset"
	@echo "  $(GREEN)train-glass$(RESET)        M01: Train 3DGS with opacity_lr=0.05"
	@echo "  $(GREEN)train-metal$(RESET)        M02: Train 3DGS with SH degree 3"
	@echo "  $(GREEN)export-mesh$(RESET)        Export PLY → OBJ → USD pipeline"
	@echo ""
	@echo "  $(GREEN)validate$(RESET)           Run all 11 validation methods"
	@echo "  $(GREEN)validate-physics$(RESET)   Run physics methods only (M06–M11)"
	@echo "  $(GREEN)validate-visual$(RESET)    Run visual methods only (M01–M05)"
	@echo "  $(GREEN)report$(RESET)             Generate HTML report from last run"
	@echo "  $(GREEN)trend$(RESET)              Show adequacy score trend"
	@echo ""
	@echo "  $(GREEN)move OBJ=chair_01 OFF=0.1,0,0$(RESET)  Move object"
	@echo "  $(GREEN)query OBJ=chair_01$(RESET)              Query object state"
	@echo "  $(GREEN)list$(RESET)               List registered objects"
	@echo "  $(GREEN)step N=50$(RESET)          Step physics simulation N times"
	@echo ""
	@echo "  $(GREEN)test$(RESET)               Run pytest (CPU / mock mode)"
	@echo "  $(GREEN)lint$(RESET)               Run ruff linter"
	@echo "  $(GREEN)clean$(RESET)              Remove all generated data"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Infrastructure ────────────────────────────────────────────────────────────
setup:
	@echo "$(CYAN)▶ Bootstrapping host...$(RESET)"
	sudo bash setup_host.sh

build:
	@echo "$(CYAN)▶ Building Docker image...$(RESET)"
	$(COMPOSE) build

up:
	@echo "$(CYAN)▶ Starting containers...$(RESET)"
	$(COMPOSE) up -d dtvf

down:
	$(COMPOSE) down

shell:
	$(COMPOSE) run --rm dtvf bash

# ── Data ──────────────────────────────────────────────────────────────────────
download:
	@echo "$(CYAN)▶ Downloading Replica room_0...$(RESET)"
	$(COMPOSE) run --rm dtvf \
		python scripts/download_replica.py --scene room_0 --output_dir data/raw/replica

# ── Training ──────────────────────────────────────────────────────────────────
train-glass:
	@echo "$(CYAN)▶ M01: Training 3DGS (glass / opacity_lr=0.05)...$(RESET)"
	$(COMPOSE) run --rm dtvf python src/visual/m01_glass.py

train-metal:
	@echo "$(CYAN)▶ M02: Training 3DGS (metal / SH degree 3)...$(RESET)"
	$(COMPOSE) run --rm dtvf python src/visual/m02_metal.py

# ── Mesh export ───────────────────────────────────────────────────────────────
export-mesh:
	@echo "$(CYAN)▶ Exporting mesh: PLY → OBJ → USD...$(RESET)"
	$(COMPOSE) run --rm dtvf python src/visual/mesh_exporter.py

# ── Validation ────────────────────────────────────────────────────────────────
validate:
	@echo "$(CYAN)▶ Running all 11 validation methods...$(RESET)"
	$(COMPOSE) run --rm dtvf \
		python scripts/run_validation.py \
		  --output data/processed/validation_report.json
	$(MAKE) report

validate-physics:
	@echo "$(CYAN)▶ Running physics validation (M06–M11)...$(RESET)"
	$(COMPOSE) run --rm dtvf \
		python scripts/run_validation.py --skip-visual \
		  --output data/processed/validation_report.json
	$(MAKE) report

validate-visual:
	@echo "$(CYAN)▶ Running visual validation (M01–M05)...$(RESET)"
	$(COMPOSE) run --rm dtvf \
		python scripts/run_validation.py \
		  --methods M01 M02 M03 M04 M05 \
		  --output data/processed/validation_report.json
	$(MAKE) report

# ── Reporting ─────────────────────────────────────────────────────────────────
report:
	@echo "$(CYAN)▶ Generating HTML report...$(RESET)"
	$(COMPOSE) run --rm dtvf \
		python -c "\
from src.reporting.report_generator import generate_report; \
from src.reporting.metrics_collector import MetricsCollector; \
import json; from pathlib import Path; \
r = json.loads(Path('data/processed/validation_report.json').read_text()); \
MetricsCollector().print_adequacy_table(r); \
generate_report(Path('data/processed/validation_report.json'), \
                Path('data/processed/validation_report.html'));"

trend:
	@echo "$(CYAN)▶ Adequacy score trend...$(RESET)"
	$(COMPOSE) run --rm dtvf \
		python -c "\
from src.reporting.metrics_collector import MetricsCollector; \
MetricsCollector().trend_summary();"

# ── Interaction ───────────────────────────────────────────────────────────────
move:
	$(COMPOSE) run --rm dtvf \
		python scripts/trigger_interaction.py \
		  --move $(OBJ) --offset $(OFF)

query:
	$(COMPOSE) run --rm dtvf \
		python scripts/trigger_interaction.py --query $(OBJ)

list:
	$(COMPOSE) run --rm dtvf \
		python scripts/trigger_interaction.py --list

step:
	$(COMPOSE) run --rm dtvf \
		python scripts/trigger_interaction.py --step $(N)

# ── Dev ───────────────────────────────────────────────────────────────────────
test:
	@echo "$(CYAN)▶ Running pytest (CPU mock mode)...$(RESET)"
	python -c "\
import sys, types; \
MOCKS=['pybullet','pybullet_data','pxr','pxr.Usd','pxr.UsdGeom', \
       'pxr.UsdPhysics','pxr.Gf','nerfstudio','torch','open3d','gsplat']; \
[setattr(sys.modules.__setitem__(m, types.ModuleType(m)) or sys.modules[m], \
         '__file__', '') for m in MOCKS]; \
import pytest; sys.exit(pytest.main(['tests/','-v','--tb=short']))"

lint:
	@echo "$(CYAN)▶ Running ruff...$(RESET)"
	ruff check $(SRC)/ $(TESTS)/

clean:
	@echo "$(CYAN)▶ Cleaning generated files...$(RESET)"
	rm -rf data/processed/ data/raw/
	find . -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete 2>/dev/null || true
	@echo "$(GREEN)Clean complete.$(RESET)"
