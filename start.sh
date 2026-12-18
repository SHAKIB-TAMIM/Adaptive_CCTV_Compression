#!/bin/bash
# ──────────────────────────────────────────────────────────
#  AI Risk-Aware CCTV Compression — One-Command Launcher
#  Starts: Server + Edge-Node (auto-discovers cameras)
#
#  The node records (recording policy v2) and sends what it stores. Settings,
#  with their defaults:
#    CCTV_RECORD_DIR=server/recordings   where the cameras' video goes
#    CCTV_EVENT_DIR=server/events        where the event clips go
#    CCTV_KEEP_GB=2                      per camera; the oldest video is deleted
#                                        beyond it, event clips never
#    CCTV_CONFIG=configs/cameras.yaml    the cameras
#    CCTV_DISCOVER=1                     0: do not look for phone cameras
# ──────────────────────────────────────────────────────────

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
# absolute: the server and the node run in directories of their own
export CCTV_RECORD_DIR="$(realpath -m "${CCTV_RECORD_DIR:-$PROJECT_DIR/server/recordings}")"
export CCTV_EVENT_DIR="$(realpath -m "${CCTV_EVENT_DIR:-$PROJECT_DIR/server/events}")"
CONFIG="$(realpath -m "${CCTV_CONFIG:-$PROJECT_DIR/configs/cameras.yaml}")"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

log()  { echo -e "${CYAN}[START]${NC} $*"; }
ok()   { echo -e "${GREEN}  ✓${NC} $*"; }
warn() { echo -e "${YELLOW}  ⚠${NC} $*"; }
fail() { echo -e "${RED}  ✗${NC} $*"; }

echo ""
echo -e "${CYAN}${BOLD}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}${BOLD}║  AI Risk-Aware CCTV Compression System                  ║${NC}"
echo -e "${CYAN}${BOLD}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

# ── Kill previous ──
log "Stopping previous instances..."
bash "$PROJECT_DIR/stop.sh" --keep-dashboard > /dev/null 2>&1    # waits for open event clips
ok "Clean"

# ── Server ──
log "Starting server..."
cd "$PROJECT_DIR/server"
setsid node server.js > /tmp/cctv_server.log 2>&1 &
for i in {1..15}; do
    fuser 5000/tcp &>/dev/null && break
    sleep 1
done
fuser 5000/tcp &>/dev/null && ok "Server ready" || { fail "Server failed"; exit 1; }

# ── Edge-node (auto-discovers cameras) ──
log "Starting edge-node (auto-discovering cameras)..."
cd "$PROJECT_DIR/edge-node"
# the faster detector where it is installed; event clips use the graphics chip and
# go back to the processor by themselves where that does not work
DETECTOR=yolo
if python3 -c "import onnxruntime" 2>/dev/null &&
   { [ -f "$PROJECT_DIR/models/yolov8n.onnx" ] || python3 -c "import onnx" 2>/dev/null; }; then
    DETECTOR=yolo-onnx
fi
DISCOVER=(--discover); [ "${CCTV_DISCOVER:-1}" = 0 ] && DISCOVER=()
setsid python3 -u camera_manager.py \
    --server http://127.0.0.1:5000 \
    --config "$CONFIG" \
    --record-dir "$CCTV_RECORD_DIR" \
    --keep-gb "${CCTV_KEEP_GB:-2}" \
    --detector $DETECTOR --archive-encoder gpu --preview-every 2 \
    "${DISCOVER[@]}" > /tmp/cctv_edge.log 2>&1 &
NODE_PID=$!
sleep 10
if kill -0 $NODE_PID 2>/dev/null; then
    ok "Edge-node started (detector: $DETECTOR)"
else
    fail "Edge-node stopped; last lines of /tmp/cctv_edge.log:"; tail -5 /tmp/cctv_edge.log
fi

# ── Dashboard ──
log "Starting dashboard..."
cd "$PROJECT_DIR/dashboard"
if ! fuser 3000/tcp &>/dev/null; then
    setsid npm run dev > /tmp/cctv_dashboard.log 2>&1 &
    sleep 3
fi
ok "Dashboard at http://localhost:3000"

# ── Done ──
CAMERAS=$(grep -c "enabled: true" "$CONFIG" 2>/dev/null || echo "?")
echo ""
echo -e "${GREEN}${BOLD}System running!${NC}"
echo -e "  Dashboard:  http://localhost:3000"
echo -e "  Settings:   http://localhost:3000/config"
echo -e "  Cameras:    $CAMERAS"
echo ""
echo -e "  Stop: ${YELLOW}./stop.sh${NC}"
echo ""
