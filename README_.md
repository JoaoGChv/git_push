# DTVF — Digital Twin Visual-Física Validation Framework

> **Plataforma modular para validar as diferenças entre Gêmeo Digital Visual e Gêmeo Digital Físico**  
> Alvo: Ubuntu 24.04 · RTX 4090 (Driver 550, CUDA 12.4) · Replica Dataset `room_0`

---

## O Objetivo do Framework
O **Digital Twin Validation Framework (DTVF)** é uma ferramenta automatizada desenvolvida para atestar o rigor técnico de simulações de Gêmeos Digitais. O seu propósito é garantir que o ambiente virtual ultrapasse a barreira da "representação visual", comportando-se física e opticamente como a sua contraparte no mundo real. 

Isso é feito através de uma **Matriz de Adequação** que pontua 11 métodos divididos em duas categorias principais:
1. **Fidelidade Visual (M01 a M05):** Avalia o comportamento da luz, renderização neural avançada (3DGS e NeRF) e captura geométrica fina.
2. **Fidelidade Física (M06 a M11):** Importa o ambiente para uma engine física (PyBullet/USD) e valida colisões, gravidade, densidade e termodinâmica.

---
---

## Arquitectura do Framework

```
dtvf/
├── Dockerfile                  # Imagem mestre (cuda:12.4.1-devel + Ada Lovelace sm_89)
├── docker-compose.yaml         # Orquestração com GPU passthrough total
├── setup_host.sh               # Bootstrap do host (Docker + NVIDIA Container Toolkit)
├── pyproject.toml              # Metadados do pacote Python
│
├── configs/
│   ├── dtvf_config.yaml        # Configuração mestre de todos os 11 métodos
│   └── id_map.json             # Mapeamento sensor-ID ↔ objeto visual
│
├── data/
│   ├── raw/replica/room_0/     # Dataset bruto (baixado por download_replica.py)
│   └── processed/              # Checkpoints, relatórios e saídas de validação
│
├── src/
│   ├── visual/                 # Engine Visual — M01 a M05
│   │   ├── m01_glass.py        # M01: 3DGS com opacity_lr=0.05
│   │   ├── m02_metal.py        # M02: SH Grau 3 (reflexos dependentes da visão)
│   │   ├── m03_floor.py        # M03: Shader especular (piso molhado/rugoso)
│   │   ├── m04_vegetation.py   # M04: Comparativo geométrico NeRF vs 3DGS
│   │   └── m05_concrete.py     # M05: Inspeção de fissuras em alta resolução
│   │
│   ├── physics/                # Engine Física — M06 a M11
│   │   ├── physics_methods.py  # M06–M11: USD/PyBullet validation strategies
│   │   └── physics_server.py   # Servidor TCP headless (PyBullet)
│   │
│   └── sync/                   # Sync Layer
│       └── twin_bridge.py      # TwinBridge: ID-Map + Real-time Loop + EventBus
│
├── scripts/
│   ├── download_replica.py     # Ingestão automática do Replica room_0
│   ├── run_validation.py       # Runner mestre dos 11 métodos
│   └── trigger_interaction.py  # CLI para interação com o Gêmeo Digital
│
└── tests/
    └── test_all_methods.py     # Suite pytest cobrindo todos os 11 métodos
```

---

## Quickstart

### 1 — Bootstrap do Host

```bash
sudo bash setup_host.sh
```

O script instala o Docker Engine, o NVIDIA Container Toolkit e configura o
daemon do Docker para usar a GPU por padrão (RTX 4090, sm_89).

### 2 — Build da Imagem

```bash
cd dtvf
docker compose build
```

A imagem compila `tiny-cuda-nn` e `colmap` com `TORCH_CUDA_ARCH_LIST=8.9`
(Ada Lovelace), garantindo kernels otimizados para a RTX 4090.

### 3 — Download do Replica Dataset

Devido a restrições recentes de autenticação no HuggingFace, recomendamos baixar o dataset Replica (room_0) através do servidor acadêmico aberto da ETH Zurich:

```bash
mkdir -p data/raw/replica
wget -O Replica_ETH.zip [https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip](https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip)
unzip Replica_ETH.zip "Replica/room_0/*" -d data/raw/
mv data/raw/Replica/room_0 data/raw/replica/room_0
mv data/raw/replica/room_0/results data/raw/replica/room_0/images
rm Replica_ETH.zip rmdir data/raw/Replica

# Engana a validação do script e gera o transforms.json
touch data/raw/replica/room_0.zip
make download
```

### 4 — Rodar Todos os 11 Métodos

```bash
docker compose run --rm dtvf \
    python scripts/run_validation.py
```

Relatório consolidado salvo em `data/processed/validation_report.json`.

### 5 — Rodar Só Métodos Físicos (sem treinar NeRF)

```bash
docker compose run --rm dtvf \
    python scripts/run_validation.py --skip-visual
```

### 6 — Interação via CLI (TwinBridge)

```bash
# Mover chair_01 +0.1 m no eixo X:
docker compose run --rm dtvf \
    python scripts/trigger_interaction.py --move chair_01 --offset 0.1,0,0

# Consultar estado físico:
docker compose run --rm dtvf \
    python scripts/trigger_interaction.py --query chair_01

# Listar todos os objetos registados:
docker compose run --rm dtvf \
    python scripts/trigger_interaction.py --list

# Avançar a simulação 50 passos:
docker compose run --rm dtvf \
    python scripts/trigger_interaction.py --step 50
```

### 7 — Viewer Nerfstudio

```bash
docker compose --profile viewer up nerfstudio_viewer
# Abrir http://localhost:7007
```

---

## Os 11 Métodos de Validação

### Engine Visual — Fidelidade de Percepção

| ID  | Nome       | Parâmetro-chave                    | Módulo             |
|-----|------------|------------------------------------|--------------------|
| M01 | Vidro      | `opacity_lr = 0.05`                | `m01_glass.py`     |
| M02 | Metal      | `sh_degree = 3` (16 coef/canal)    | `m02_metal.py`     |
| M03 | Piso       | Blinn-Phong especular + depth grad | `m03_floor.py`     |
| M04 | Vegetação  | Chamfer Distance NeRF vs 3DGS      | `m04_vegetation.py`|
| M05 | Concreto   | Canny 50/150 + aspect ratio ≥ 3    | `m05_concrete.py`  |

### Engine Física — Fidelidade de Predição

| ID  | Nome        | Parâmetro-chave                    | API USD / PyBullet              |
|-----|-------------|------------------------------------|---------------------------------|
| M06 | Colisão     | `UsdPhysics.CollisionAPI`          | `physics_methods.py:M06`        |
| M07 | Densidade   | 2400 kg/m³ → `MassAPI`             | `physics_methods.py:M07`        |
| M08 | Atrito      | μs=0.65, μd=0.55 → `MaterialAPI`  | `physics_methods.py:M08`        |
| M09 | Tensão      | `MeshCollisionAPI` + σ/E mock      | `physics_methods.py:M09`        |
| M10 | Temperatura | Heatmap jet por distância à fonte  | `physics_methods.py:M10`        |
| M11 | Restituição | e=0.10 → PyBullet rigid-body sim   | `physics_methods.py:M11`        |

---

## Sync Layer — TwinBridge

O `TwinBridge` é o componente central que sincroniza os dois gêmeos:

```
┌──────────────────┐    TCP/6006    ┌─────────────────────┐
│  PhysicsServer   │◄──────────────►│   PhysicsClient     │
│  (PyBullet)      │                │   (TwinBridge)      │
└──────────────────┘                └────────┬────────────┘
                                             │ transforms
                                    ┌────────▼────────────┐
                                    │  TransformBackend   │
                                    │  (InMemory / WS)    │
                                    └────────┬────────────┘
                                             │ ws://7007
                                    ┌────────▼────────────┐
                                    │ Nerfstudio Viewer   │
                                    │  (3DGS Gaussians)   │
                                    └─────────────────────┘
```

**Padrões de Projeto:**
- **Singleton**: `TwinBridge`, `GlassTrainConfig` — uma instância por processo
- **Observer**: `EventBus` — subscribers notificados em `POSITION_CHANGED`, `INTERACTION_TRIGGER`, `SYNC_ERROR`
- **Strategy**: `TransformBackend` — `InMemoryTransformBackend` para testes, `NerfstudioWebSocketBackend` para produção

---

## Testes

```bash
docker compose run --rm dtvf pytest tests/ -v --tb=short
```

Cobertura: 28 testes unitários / integração cobrindo todos os 11 métodos + TwinBridge.

---

## Dependências Principais

| Componente       | Versão / Fonte                             |
|------------------|--------------------------------------------|
| Base Image       | `nvidia/cuda:12.4.1-devel-ubuntu22.04`     |
| PyTorch          | 2.3.1 + cu124                              |
| tiny-cuda-nn     | latest (compiled sm_89)                    |
| gsplat           | latest (PyPI)                              |
| Nerfstudio       | latest (PyPI)                              |
| COLMAP           | latest (source, CUDA ON, sm_89)            |
| PyBullet         | latest (PyPI)                              |
| usd-core (pxr)   | latest (PyPI wheel)                        |
| pyvista          | latest (PyPI)                              |

---

## Variáveis de Ambiente Relevantes

| Variável                   | Valor           | Efeito                              |
|----------------------------|-----------------|-------------------------------------|
| `TORCH_CUDA_ARCH_LIST`     | `8.9`           | Kernels Ada Lovelace                |
| `TCNN_CUDA_ARCHITECTURES`  | `89`            | tiny-cuda-nn para RTX 4090          |
| `CUDA_DEVICE_ORDER`        | `PCI_BUS_ID`    | Seleção estável de GPU              |
| `NVIDIA_VISIBLE_DEVICES`   | `all`           | Expõe todas as GPUs ao container    |
| `NVIDIA_DRIVER_CAPABILITIES`| `all`          | Compute + Graphics + Utility        |
