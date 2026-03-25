#!/usr/bin/env bash
# =============================================================================
# scripts/fix_docker.sh
# Diagnóstico e correção do Docker daemon quando o setup_host.sh falha
# no passo "systemctl restart docker".
#
# Causa raiz mais comum:
#   O daemon.json foi escrito com "default-runtime": "nvidia" mas o Docker
#   tentou reiniciar antes do nvidia-container-runtime estar no PATH,
#   causando "Job for docker.service failed".
#
# Uso: sudo bash scripts/fix_docker.sh
# =============================================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[1;36m'; NC='\033[0m'
log()  { echo -e "${GREEN}[FIX]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
die()  { echo -e "${RED}[ERR]${NC}  $*" >&2; exit 1; }

[[ "$EUID" -ne 0 ]] && die "Run as root: sudo bash scripts/fix_docker.sh"

# ── Passo 1: Diagnóstico ──────────────────────────────────────────────────────
echo ""
log "════════ DIAGNÓSTICO ════════"

log "Status do docker.service:"
systemctl status docker.service --no-pager -l 2>&1 | head -25 || true

echo ""
log "Últimas 30 linhas do journal:"
journalctl -u docker.service --no-pager -n 30 2>&1 || true

echo ""
log "daemon.json atual:"
cat /etc/docker/daemon.json 2>/dev/null || echo "(não existe)"

echo ""
log "nvidia-container-runtime:"
command -v nvidia-container-runtime 2>/dev/null \
    && echo "  Encontrado: $(command -v nvidia-container-runtime)" \
    || echo "  NÃO encontrado no PATH"

# ── Passo 2: Verificar se o runtime está registrado ───────────────────────────
echo ""
log "════════ CORREÇÃO ════════"

# Verificar se nvidia-container-runtime existe em localizações alternativas
RUNTIME_PATH=""
for p in /usr/bin/nvidia-container-runtime \
          /usr/local/bin/nvidia-container-runtime \
          /usr/lib/nvidia-container-runtime; do
    if [ -x "$p" ]; then
        RUNTIME_PATH="$p"
        log "Runtime encontrado em: $RUNTIME_PATH"
        break
    fi
done

if [ -z "$RUNTIME_PATH" ]; then
    warn "nvidia-container-runtime não encontrado."
    log "Tentando reconfigurar via nvidia-ctk..."
    if command -v nvidia-ctk &>/dev/null; then
        nvidia-ctk runtime configure --runtime=docker
        log "nvidia-ctk configurou o runtime."
        RUNTIME_PATH=$(command -v nvidia-container-runtime 2>/dev/null || echo "")
    else
        die "nvidia-ctk também não encontrado. Reinstale o NVIDIA Container Toolkit:\n  sudo apt-get install -y nvidia-container-toolkit"
    fi
fi

# ── Passo 3: Reescrever daemon.json limpo ────────────────────────────────────
log "Reescrevendo /etc/docker/daemon.json..."
cat > /etc/docker/daemon.json << EOF
{
  "default-runtime": "nvidia",
  "runtimes": {
    "nvidia": {
      "path": "${RUNTIME_PATH:-nvidia-container-runtime}",
      "runtimeArgs": []
    }
  },
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "50m",
    "max-file": "3"
  }
}
EOF

log "Novo daemon.json:"
cat /etc/docker/daemon.json

# ── Passo 4: Limpar estado antigo ────────────────────────────────────────────
log "Limpando estado antigo do daemon..."
rm -f /var/run/docker.sock
rm -f /var/run/docker.pid

# ── Passo 5: Restart containerd → docker ─────────────────────────────────────
log "Reiniciando containerd..."
systemctl restart containerd
sleep 2
log "containerd status: $(systemctl is-active containerd)"

log "Iniciando docker.service..."
systemctl start docker
sleep 3

# Aguardar socket (até 20 s)
log "Aguardando socket /var/run/docker.sock..."
for i in $(seq 1 20); do
    [ -S /var/run/docker.sock ] && break
    echo -n "."
    sleep 1
done
echo ""

# ── Passo 6: Verificar resultado ──────────────────────────────────────────────
if systemctl is-active --quiet docker; then
    log "✓ Docker daemon rodando!"
    docker version --format \
        'Client: v{{.Client.Version}}  |  Server Engine: v{{.Server.Engine.Version}}'
else
    echo ""
    die "Docker ainda com falha após correção.\nJournal detalhado:\n$(journalctl -u docker.service --no-pager -n 40)"
fi

# ── Passo 7: Habilitar no boot ────────────────────────────────────────────────
systemctl enable docker 2>/dev/null || true
log "Docker habilitado no boot."

# ── Passo 8: Smoke test GPU ───────────────────────────────────────────────────
echo ""
log "════════ TESTE DE GPU ════════"

if docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 \
        nvidia-smi --query-gpu=name,driver_version,memory.total \
        --format=csv,noheader 2>/dev/null; then
    log "✓ GPU acessível dentro do Docker!"
else
    warn "Teste de GPU falhou. Verifique:"
    warn "  1. O driver NVIDIA 550 está instalado: nvidia-smi"
    warn "  2. O nvidia-container-toolkit está correto: nvidia-ctk --version"
    warn "  3. Tente: docker run --rm --runtime=nvidia nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi"
fi

echo ""
log "════════ PRÓXIMOS PASSOS ════════"
echo "  cd ~/dtvf"
echo "  docker compose build"
