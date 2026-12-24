"""tools/calibrate_driver - the one calibrate driver (P6 item 4; ref/PLAN-migration.md P6.4, ARCH 4.2).

One driver replaces tools/calibrate*.py and tools/qfn_calibrate.py as the calibration: per family it runs
the same measured sweeps the old per-engine tools ran - every measurement kept, the same outputs - and writes
the machine tuning profile (var/tuning/<device-key>.toml, CFG-6) from what it measured, with the guardrails
(D-024: exact choices only, evidence per entry) and the tuning-ABI validity (S-16).  The old entry points
stay beside it as thin shims that print the new command (their removal is a later P item); the shims
re-export these families' functions, so every caller (saguaro.py, setup.py) and every test keeps working on
the same code.

    python tools/calibrate_driver.py <family> <config.json>   [--profile-dir DIR] [--no-profile]
                                                              [--device KEY] [--device-name NAME]
                                                              [--driver-major N] [--date YYYY-MM-DD]
    python tools/calibrate_driver.py families                 (the families and what each measures)
    python tools/calibrate_driver.py check <profile.toml>     (the guardrails + the ABI/driver validity)

The families (one per old entry point): strata (tools/calibrate.py: the PCIe share, the draft floor, the CPU
workers, the prefill pipe), glm (tools/calibrate_glm.py: the CPU lane's share, threads and disk reads), ds4-tp
(tools/calibrate_ds4_tp.py: --tp and the CPU threads), draft (tools/calibrate_draft.py: DFlash2 or the MTP
block), ds4 (tools/calibrate_ds4.py: DSpark or none), mm3-prefill (tools/calibrate_mm3_prefill.py: the chunk and
the GEMM backend), qfn (tools/qfn_calibrate.py: the Lamina drafter on and off).  The drafter A/B families
measure a config decision, not a tuning-table field: they write no profile row and say so in one line.

The result JSON the old tools printed stays what this prints (the measurements' own outputs, unchanged);
the profile notes go beside it.  The family modules (strata, glm, ds4_tp, draft, ds4, mm3_prefill, qfn)
carry the old tools' measurement code; profile.py carries the machine-profile layer (schema, guardrails,
validity, the writer and the checker the load's resolver will reuse).  CPU only here: the probes read
procfs/sysfs and the tree's own files; a calibration run itself is card work (the manager's) - ds4-tp's
config GPUs come from setup.gpus() (nvidia-smi) exactly as the old tool's __main__ read them.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

# (the old tools' own bootstrap: the repo root and tools/ importable, however this package is reached -
# through a shim, the CLI, or a test)
ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from . import profile  # noqa: E402,F401  (the machine-profile layer)

# The families, in the order the old tools' entry points were: one per replaced script.
FAMILIES = ("strata", "glm", "ds4-tp", "draft", "ds4", "mm3-prefill", "qfn")
WHAT = {
    "strata": "the PCIe share, the draft floor, the CPU workers, the prefill pipe (old tools/calibrate.py)",
    "glm": "the CPU lane's PCIe share, threads and disk-read size (old tools/calibrate_glm.py)",
    "ds4-tp": "--tp and the CPU threads, one engine start per setting (old tools/calibrate_ds4_tp.py)",
    "draft": "DFlash2 or the MTP block, sustained speed (old tools/calibrate_draft.py)",
    "ds4": "DSpark or none, sustained speed (old tools/calibrate_ds4.py)",
    "mm3-prefill": "the prompt chunk and the dense GEMMs' backend (old tools/calibrate_mm3_prefill.py)",
    "qfn": "the Lamina MTP drafter on and off (old tools/qfn_calibrate.py)",
}


def _measure(family: str, cfg: dict, say, start_engine=None, vram=None, runner=None, via=None, config_path=None):
    """One family's calibration, on the driver's own module: the same call the old __main__ made.  `via` (the
    old entry point's module, when a caller reaches the driver through it) is what the families resolve their
    patchable names through - prompt_ids, tp_candidates, usable_cpus, requests, measure, server, run_engine -
    so a patch a test or a caller sets there reaches the run exactly as the old module-global calls did.
    `config_path` (the config's file on disk) is what qfn's and strata's started engines read their "settings"
    block from when this measurement builds its own start_engine (GitHub #33); the other families ignore it."""
    if family == "strata":
        from . import strata as F
        return F.run(cfg, say=say, start_engine=start_engine, config_path=config_path)
    if family == "glm":
        from . import glm as F
        return F.run(cfg, say=say, start_engine=start_engine, _via=via)
    if family == "ds4-tp":
        from . import ds4_tp as F
        return F.run(cfg, vram if vram is not None else [], say=say, start_engine=start_engine, _via=via)
    if family == "draft":
        from . import draft as F
        return F.run(F.without_dflash(cfg), cfg, say=say, start_engine=start_engine, _via=via)
    if family == "ds4":
        from . import ds4 as F
        return F.run(cfg, say=say, start_engine=start_engine)
    if family == "mm3-prefill":
        from . import mm3_prefill as F
        return F.run(cfg, say=say, runner=runner, _via=via)
    if family == "qfn":
        from . import qfn as F
        return F.run(cfg, say=say, start_engine=start_engine, config_path=config_path)
    raise SystemExit(f"unknown family {family!r}: {', '.join(FAMILIES)}")


def _write_profile(family: str, cfg: dict, res: dict, note, profile_dir=None, device=None, device_name=None,
                   driver_major=None, date=None):
    """The machine profile this family's measurement earns (CFG-6): the rows the guardrails admit, the device
    block, the made_by block (the tuning ABI's validity key, S-16), written beside the file's other rows.
    Returns the path, or None when the family earned no row (the drafter A/B calibrations - and the notes
    say which)."""
    dmaj = driver_major if driver_major is not None else profile.driver_major()
    stamp = profile.build_stamp_of(cfg.get("exe"))
    rows, notes = profile.rows_for(family, cfg, res, date=date, build_stamp=stamp, driver_major=dmaj)
    for line in notes:
        note(line)
    if not rows:
        return None
    dev = profile.device_block(cfg, key=device, name=device_name, driver_major_=dmaj, say=note)
    if dev["key"] != profile.machine_key(cfg):
        note(f"  the profile is filed under {dev['key']}, the load looks up {profile.machine_key(cfg)}: name "
             f"{dev['key']} in the config's device block for the engine to read it")
    made = profile.made_by(date=date, build_stamp=stamp)
    path = profile.write_profile(profile.profile_dir() if profile_dir is None else Path(profile_dir), dev, made,
                                 rows, say=note)
    note(f"profile: {path} ({len(rows)} row{'s' if len(rows) != 1 else ''}: "
         + ", ".join(f"{r['family']}/{r['quant']}" for r in rows) + ")")
    return path


def run_family(family: str, cfg: dict, say=print, *, start_engine=None, vram=None, runner=None, via=None,
               profile_dir=None, no_profile=False, device=None, device_name=None, driver_major=None,
               date=None, note=print, config_path=None) -> dict:
    """One family's calibration on `cfg`, then its machine profile: returns the family's result - the old
    tool's own output, unchanged.  The injections (start_engine, vram, runner, via) are what the tests and
    any in-process caller use for recorded inputs; the CLI passes none of them but vram (the config's GPUs'
    memory, as the old tool's __main__ read it).  no_profile: measure only.  note: where the profile's
    one-line notes go.  config_path: the config's file on disk, what qfn's and strata's engines read their
    "settings" block from when the measurement builds its own start_engine (GitHub #33)."""
    res = _measure(family, cfg, say, start_engine=start_engine, vram=vram, runner=runner, via=via,
                   config_path=config_path)
    if not no_profile:
        _write_profile(family, cfg, res, note, profile_dir=profile_dir, device=device, device_name=device_name,
                       driver_major=driver_major, date=date)
    return res


def _check(path: str) -> int:
    """`check`: a profile file against this tree - the guardrails row by row, the tuning ABI and the driver
    major for the file (CFG-6, S-16).  Exit 0 when the load may use it, 1 when it is ignored."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"{path}: not readable TOML ({e}): ignored")
        return 1
    if not isinstance(data, dict):
        print(f"{path}: not a table: ignored")
        return 1
    ok, kept, lines = profile.validate_profile(data, path=str(path))
    for line in lines:
        print(line)
    print(f"{path}: {'usable' if ok else 'ignored'}"
          + (f" ({len(kept)} row{'s' if len(kept) != 1 else ''} pass the guardrails)" if ok else ""))
    return 0 if ok else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "families":
        for f in FAMILIES:
            print(f"{f}: {WHAT[f]}")
        return 0
    if argv and argv[0] == "check":
        if len(argv) != 2:
            print("usage: calibrate_driver.py check <profile.toml>", file=sys.stderr)
            return 2
        return _check(argv[1])
    ap = argparse.ArgumentParser(prog="calibrate_driver.py", allow_abbrev=False)
    ap.add_argument("family", choices=FAMILIES, help="the calibration to run (one per old entry point)")
    ap.add_argument("config", help="the model config JSON (the old tools' own)")
    ap.add_argument("--profile-dir", default=None,
                    help=f"where the machine profile goes (default: {profile.profile_dir()})")
    ap.add_argument("--no-profile", action="store_true", help="measure only: write no machine profile")
    ap.add_argument("--device", default=None, help="the device key the profile is filed under "
                                                   "(default: the config's device block, else a probe, else "
                                                   "a synthesized key that says it is one)")
    ap.add_argument("--device-name", default=None)
    ap.add_argument("--driver-major", type=int, default=None,
                    help="the driver major the measurement ran with (default: probed from procfs)")
    ap.add_argument("--date", default=None, help="the evidence's date (default: today)")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    args = [str(x) for x in (cfg.get("args") or [])]
    # (the old entry points' own guards, as they were)
    if a.family == "draft" and "--dflash" not in args[:-1]:
        sys.exit("this config does not draft with DFlash2 (no --dflash in its args)")
    if a.family == "ds4":
        from . import ds4 as F
        if not F.has_drafter(cfg):
            sys.exit("this config's pack has no DSpark drafter")
    if a.family == "qfn":
        from . import qfn as F
        if F.mtp_dir(cfg) is None:
            sys.exit("this config has no --mtp folder: it starts without the Lamina drafter")
    vram = None
    if a.family == "ds4-tp":
        import setup as S                                              # (the old tool's __main__: the GPUs' memory)
        found = {g["index"]: g for g in S.gpus() or []}
        vram = [found[i]["vram_gb"] for i in cfg.get("gpu") or [] if i in found]
    res = run_family(a.family, cfg, say=print, vram=vram, profile_dir=a.profile_dir, no_profile=a.no_profile,
                     device=a.device, device_name=a.device_name, driver_major=a.driver_major, date=a.date,
                     config_path=a.config)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())