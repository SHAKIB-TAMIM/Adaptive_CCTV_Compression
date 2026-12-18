#!/usr/bin/env python3
"""Stop all CCTV system processes (cross-platform)."""
import subprocess
import sys
import os
import time

if sys.platform != 'win32':
    # one implementation: stop.sh lets the node finish its event clips first
    here = os.path.dirname(os.path.abspath(__file__))
    sys.exit(subprocess.run(["bash", os.path.join(here, "stop.sh")]).returncode)
else:
    # Windows: use taskkill
    for proc in ["node.exe", "ffmpeg.exe"]:
        subprocess.run(["taskkill", "/F", "/IM", proc], capture_output=True)
    print("  ✓ Processes killed")

time.sleep(1)
print("\nAll stopped.")
