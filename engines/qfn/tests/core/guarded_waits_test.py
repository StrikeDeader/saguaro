"""Every engine file that makes a whole-device wait includes the checked calls (guarded_waits.hpp)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALL = re.compile(r"\bcuda(DeviceSynchronize|Free|FreeHost|HostUnregister|GraphExecDestroy)\s*\(")
# tools and the paths a serving engine does not have beside its windows
OUTSIDE = re.compile(r"(_bench|_parity|_main|_test)\.cpp$|/(dflash2|dmtp|remote_experts|native_dense|native_head|weights|graph)\.cpp$")
bad = []
for d in ("src/core", "src/prefill", "src/program"):
    for f in sorted((ROOT / d).glob("*.cpp")):
        text = f.read_text(encoding="utf-8")
        code = re.sub(r"//.*", "", text)
        if CALL.search(code) and not OUTSIDE.search(str(f)) and "saguaro_qfn/core/guarded_waits.hpp" not in text:
            bad.append(str(f.relative_to(ROOT)))
print("guarded_waits_test:", "all passed" if not bad else "missing in " + ", ".join(bad))
sys.exit(bool(bad))
