"""A whole-device wait of the serving engine holds the capture lock (device_sync(), or host_gate_lock_beside): beside
another thread's open graph capture a bare one is refused and ends that capture, and the engine with it."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALL = re.compile(r"\bcudaDeviceSynchronize\s*\(")
BESIDE = re.compile(r"host_gate_lock_beside\([^;]*?capture_mutex\(\)[^{]*\{.*?\n    \}\);", re.S)
# tools, and the two drafters that run for one conversation only (no other thread beside them)
OUTSIDE = re.compile(r"(_bench|_parity|_main|_test)\.cpp$|/(dflash2|dmtp)\.cpp$")
bad = []
for d in ("src/core", "src/prefill", "src/program", "src/sched", "src/conv"):
    for f in sorted((ROOT / d).glob("*.[ch]pp")):
        if OUTSIDE.search(str(f)):
            continue
        code = BESIDE.sub("", re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', re.sub(r"//.*", "", f.read_text(encoding="utf-8"))))
        bad += [str(f.relative_to(ROOT))] * len(CALL.findall(code))
print("capture_waits_test:", "all passed" if not bad else "bare whole-device wait in " + ", ".join(bad))
sys.exit(bool(bad))
