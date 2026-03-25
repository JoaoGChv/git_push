#!/usr/bin/env bash
# =============================================================================
# setup_host.sh — DTVF Framework Host Bootstrapper
# Target: Ubuntu 24.04 + RTX 4090 (Driver 550, CUDA 12.4)
# =============================================================================
set -euo pipefail

# ── Colours ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[DTVF]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
die()  { echo -e "${RED}[ERR]${NC}  $*" >&2; exit 1; }

# ── Pre-flight ────────────────────────────────────────────────────────────────
[[ "$EUID" -ne 0 ]] && die "Run as root or via sudo."
[[ "$(lsb_release -rs)" != "24.04" ]] && warn "Tested on Ubuntu 24.04 only."

# ── 1. Docker Engine ──────────────────────────────────────────────────────────
log "Installing Docker Engine..."
apt-get update -qq
apt-get install -y --no-install-recommends ca-certificates curl gnupg lsb-release

install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
   https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" \
  > /etc/apt/sources.list.d/docker.list

apt-get update -qq
apt-get install -y --no-install-recommends \
  docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

systemctl enable --now docker
log "Docker Engine installed: $(docker --version)"

# ── 2. NVIDIA Container Toolkit ───────────────────────────────────────────────
log "Installing NVIDIA Container Toolkit..."
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update -qq
apt-get install -y --no-install-recommends nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
log "NVIDIA Container Toolkit installed."

# ── 3. Docker Daemon — GPU default runtime ────────────────────────────────────
log "Configuring Docker daemon for RTX 4090 (Ada Lovelace / sm_89)..."
cat > /etc/docker/daemon.json <<'EOF'
{
  "default-runtime": "nvidia",
  "runtimes": {
    "nvidia": {
      "path": "nvidia-container-runtime",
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
# Restart containerd first, then docker, with a readiness wait
systemctl restart containerd
sleep 2
systemctl restart docker || true

# Wait up to 15 s for the socket to appear
for i in $(seq 1 15); do
    [ -S /var/run/docker.sock ] && break
    sleep 1
done

if systemctl is-active --quiet docker; then
    log "Docker daemon reconfigured with nvidia as default runtime."
else
    warn "Docker daemon failed to start after daemon.json rewrite."
    warn "Run the separate fix script: sudo bash scripts/fix_docker.sh"
    journalctl -u docker.service --no-pager -n 20
fi

# ── 4. Directory Structure ────────────────────────────────────────────────────
log "Creating DTVF project structure..."
DTVF_ROOT="${DTVF_ROOT:-$HOME/dtvf}"

declare -a DIRS=(
  "$DTVF_ROOT/configs"
  "$DTVF_ROOT/data/raw"
  "$DTVF_ROOT/data/processed"
  "$DTVF_ROOT/src/visual"
  "$DTVF_ROOT/src/physics"
  "$DTVF_ROOT/src/sync"
  "$DTVF_ROOT/scripts"
)

for d in "${DIRS[@]}"; do
  mkdir -p "$d"
  log "  created → $d"
done

# Persist ownership to the invoking user (sudo safe)
REAL_USER="${SUDO_USER:-$USER}"
chown -R "$REAL_USER":"$REAL_USER" "$DTVF_ROOT"

# ── 5. Verify GPU ─────────────────────────────────────────────────────────────
log "GPU sanity check..."
if nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null; then
  log "GPU detected successfully."
else
  warn "nvidia-smi failed — ensure Driver 550 is installed before proceeding."
fi

# ── 6. Docker GPU smoke test ──────────────────────────────────────────────────
log "Running Docker GPU smoke test..."
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi \
  && log "Docker GPU passthrough: OK" \
  || warn "Docker GPU test failed — check daemon configuration."

log "setup_host.sh complete. Project root: $DTVF_ROOT"
echo ""
echo "Next steps:"
echo "  cd $DTVF_ROOT"
echo "  docker compose build"
echo "  docker compose up -d"
