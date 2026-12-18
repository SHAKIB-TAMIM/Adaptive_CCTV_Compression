#!/bin/bash
# ──────────────────────────────────────────────
#  Stop all CCTV system processes
#  --keep-dashboard: leave port 3000 alone (start.sh)
# ──────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}[STOP]${NC} Stopping CCTV system..."

# The node first, and with time to finish: an open event clip is encoded to its end
# and gets its manifest, without which it is no evidence. The names are matched with
# a space or slash before them, so that tests of these files are left alone, and only
# in programs: a shell that has the name in its command line is not the node.
programs() {
    for p in $(pgrep -f "$1"); do
        case "$(cat "/proc/$p/comm" 2>/dev/null)" in bash|sh|dash|zsh|fish|"") ;; *) echo "$p" ;; esac
    done
}
node_pids() { programs 'python3?[^ ]* (.*[ /])?(camera_manager|capture_stream)\.py'; }
NODE=$(node_pids)
if [ -n "$NODE" ]; then
    kill -TERM $NODE 2>/dev/null
    for i in {1..180}; do
        [ -z "$(node_pids)" ] && break
        [ "$i" = 6 ] && echo -e "${YELLOW}  …${NC} Edge-node is finishing its event clips"
        sleep 0.5
    done
    NODE=$(node_pids)
    if [ -n "$NODE" ]; then
        kill -KILL $NODE 2>/dev/null
        echo -e "${RED}  !${NC} Edge-node did not finish in 90 s and was killed: its last event clip has no manifest"
    else
        echo -e "${GREEN}  ✓${NC} Edge-node stopped"
    fi
else
    echo -e "${YELLOW}  -${NC} Edge-node was not running"
fi
SERVER=$(programs 'node server\.js')
if [ -n "$SERVER" ]; then
    kill $SERVER 2>/dev/null
    echo -e "${GREEN}  ✓${NC} Server stopped"
else
    echo -e "${YELLOW}  -${NC} Server was not running"
fi

# Kill orphaned FFmpeg processes on our UDP ports
LEFT=$(programs 'ffmpeg.*udp://127\.0\.0\.1:123[0-9]')
[ -n "$LEFT" ] && kill $LEFT 2>/dev/null && echo -e "${GREEN}  ✓${NC} FFmpeg processes killed"

# The node has let go of the webcam by now; another program that uses it (a video
# call) is named, not killed
if USER_OF=$(fuser /dev/video0 2>/dev/null); then
    echo -e "${YELLOW}  !${NC} Webcam in use by: $(ps -o comm= -p "$(echo $USER_OF | tr ' ' ',')" | sort -u | tr '\n' ' ')"
fi

sleep 1

# Verify. fuser names the program that owns the port, not the browsers connected to
# it (lsof does), and it finds the Next.js server (lsof does not)
free_port() {
    fuser "$1/tcp" &>/dev/null || return
    fuser -k -TERM "$1/tcp" &>/dev/null
    for i in {1..10}; do fuser "$1/tcp" &>/dev/null || break; sleep 0.3; done
    fuser -k -KILL "$1/tcp" &>/dev/null
    echo -e "${GREEN}  ✓${NC} Port $1 freed"
}
free_port 5000
[ "$1" = "--keep-dashboard" ] || free_port 3000

echo ""
echo -e "${GREEN}All stopped.${NC}"
