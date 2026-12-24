"""tools/calibrate_driver/profile.py - the machine tuning profile (CFG-6, ARCH 4.2; D-024, S-16).

One driver writes one file per machine - `var/tuning/<device-key>.toml` - and the load reads it beside the
compiled tuning table: the box's own measurement wins over the compiled exact-arch row (D-024), within the
guardrails:

  - exact choices only (D-024, ARCH 4.2): a row names tuning fields - tiles, rows, threads, pipeline depth,
    worker count - and never a lossy feature (DET-6/Turbo) and never a field that could change a result;
    a row naming anything else is rejected with one log line, the rest still applies;
  - evidence per entry (D-024): the measured numbers, the date, the build stamp and the driver each value
    was measured with;
  - validity by tuning ABI (S-16, amending D-024's "another build" clause): a profile is used when its
    `tuning_abi` and its `driver_major` match this tree's; a mismatch is ignored with one line until
    `saguaro calibrate` runs again.  The build stamp is recorded for bug reports only.

The schema is ARCH 4.2's:

    schema = 1
    device  = { key = "nv:10de:1eb8:sm_75", name = "Tesla T4", driver_major = 580, host_cpu = "E5-2660 v2" }
    made_by = { tool = "saguaro calibrate 1.3.10", date = "2026-12-20", build_stamp = "...", tuning_abi = "..." }
    [[row]]
    family = "qfn"
    quant = "UD-Q4_K_XL"
    values   = { prefill_pipe = 1536, pcie_frac = 0.2 }
    evidence = { solo = 78.9, gain = 0.021, date = "...", build_stamp = "...", driver_major = 580 }

Written by tools/calibrate_driver.py (P6 item 4), one subcommand per family, from the measurements the
old per-engine tools made.  Read and checked at load by the config resolver (a later P item; this
module's `validate_profile` is that half of CFG-6, pinned here).  CPU only: the probes read procfs/sysfs
and the tree's own files, never the cards - a calibration run itself is card work (the manager's).

The device key's colons are kept in the file and kept out of the file NAME (`profile_path`: Windows
filenames carry no colon); the resolver looks a key up through the same helper.
"""
from __future__ import annotations

import os
import platform
import re
import statistics
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1
# The tuning ABI this tree mints today (CFG-6, S-16): a hash of the kernel-variant ids and the exact-choice
# field definitions, generated with the tuning tables.  The kernel registry (P6 item 3) and the resolver do
# not exist yet and tools/gen_tuning_table.py deliberately mints nothing ("hashing nothing today would mint
# a constant that looks real"), so until they do, every profile records "pending": a profile stays current
# while the tree mints "pending", and the day the real hash lands, profiles recorded against it are ignored
# with one line until re-calibrated - CFG-6's lifecycle.  The seam: `current_tuning_abi` reads the generated
# header, so the generator only has to emit the constant for profiles to start carrying the real hash.
PENDING_ABI = "pending"
TUNING_HEADER = ROOT / "include" / "saguaro" / "config" / "tuning_table_generated.hpp"

# The guardrail's field sets (D-024, CFG-6, ARCH 4.2): per engine family, the exact-choice tuning fields a
# profile row may name - tiles, rows, threads, pipeline depth, worker count and the engine's own split/IO
# knobs, none of them lossy (DET-6) and none of them a result change.  A row naming anything else is
# rejected with one log line, the rest still applies.
CALIBRATABLE = {
    "qfn": ("pcie_frac", "spec_min_p", "cpu_workers", "prefill_pipe"),
    "glm": ("pcie_frac", "cpu_threads", "read_chunks"),
    "ds4": ("tp", "cpu_threads"),
    "mm3": ("chunk",),
}
# Named for the rejection lines: the lossy mode's keys (DET-6, D-034) and other fields a hand-written
# profile might carry that are not tuning fields at all.
LOSSY = ("turbo", "turbo_drop", "turbo_skip", "fast", "lossy", "draft", "dflash", "dspark", "mtp")
# The driver family (one per old entry point) -> the engine family its rows are keyed on.  The drafter
# A/B families (draft, ds4, qfn) measure a choice between drafters, which is a config decision, not a
# tuning-table field: they write no row (the guardrail names exact tuning fields only).
ROW_FAMILY = {"strata": "qfn", "glm": "glm", "ds4-tp": "ds4", "mm3-prefill": "mm3"}
# The old tools' settings keys -> the profile's field names (values keep the measurement's own numbers).
STRATA_FLAGS = {"--pcie-frac": "pcie_frac", "--spec-min-p": "spec_min_p",
                "--pool-workers": "cpu_workers", "--prefill-pipe": "prefill_pipe"}
GLM_ENVS = {"SAGUARO_GLM_PCIE_SHARE": "pcie_frac", "SAGUARO_GLM_CPU_LANE": "cpu_threads",
            "SAGUARO_GLM_READ_CHUNKS": "read_chunks"}


def number(v):
    """A measured setting's value as the profile carries it: "500" -> 500, "0.20" -> 0.2, a number stays
    one, anything else the string.  (The int attempt is for strings only - int(0.55) would truncate.)"""
    if isinstance(v, bool) or v is None or isinstance(v, (int, float)):
        return v
    try:
        return int(v)
    except (TypeError, ValueError):
        pass
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def quant_of(cfg: dict) -> str:
    """The model a row is keyed on: the installer record's quant, else the config's model name."""
    inst = cfg.get("installer") or {}
    for k in ("quant", "qwen_quant", "ds4_quant", "mm3_quant"):
        if inst.get(k):
            return str(inst[k])
    return str(cfg.get("model_name") or "unknown")


def engine_family(driver_family: str, cfg: dict) -> str | None:
    """The engine family a driver family's rows are keyed on; None: this family writes no row (the
    drafter A/B calibrations measure a config decision, not a tuning field)."""
    return ROW_FAMILY.get(driver_family)


def _median(rates) -> float:
    out = [float(x) for x in (rates or []) if x]
    return statistics.median(out) if out else 0.0


def _gain(solo, own) -> float | None:
    """The chosen settings' speed over the baseline's, as the load line's "+x %" (D-024); None when either
    side did not measure."""
    if solo and own and own > 0:
        return round(float(solo) / float(own) - 1.0, 4)
    return None


def _evidence(base: dict, date: str, build_stamp: str, driver_major) -> dict:
    """Evidence per entry (D-024): the numbers plus the date, the build stamp and the driver they were
    measured with.  Empty numbers stay out."""
    ev = {k: v for k, v in base.items() if v is not None}
    ev["date"] = date
    ev["build_stamp"] = build_stamp
    if driver_major is not None:
        ev["driver_major"] = driver_major
    return ev


def rows_for(driver_family: str, cfg: dict, result: dict, *, date: str | None = None,
             build_stamp: str = "none", driver_major=None) -> tuple[list, list]:
    """The profile rows a family's measurement result carries, and the one-line-per-item notes the driver
    prints beside them (guardrail rejections, "no row" reasons).  The rows hold the settings the old tool
    would have written into the config - and only the exact-choice fields CALIBRATABLE names: a value the
    guardrail rejects (a lossy key, a non-tuning field such as MM3's GEMM backend, which can round
    differently) is left out with one line, the rest still applies (ARCH 4.2, D-024)."""
    date = date or time.strftime("%Y-%m-%d")
    family = engine_family(driver_family, cfg)
    if family is None:
        return [], [f"the {driver_family} calibration measures a drafter choice: a config decision, not a "
                     "tuning field (D-024: exact tuning fields only) - no profile row"]
    values, rejected = {}, []
    for field, (key, raw) in _settings_of(driver_family, result).items():
        if field in LOSSY or field not in CALIBRATABLE[family]:
            name = key if field == key else f"{key} ({field})"
            rejected.append(f"{name}: not an exact-choice field ({_reason(field)}): rejected, the rest "
                            "still applies (D-024)")
            continue
        values[field] = number(raw)
    if not values:
        return [], rejected
    evidence = _evidence_of(driver_family, result, date, build_stamp, driver_major)
    return [{"family": family, "quant": quant_of(cfg), "values": values, "evidence": evidence}], rejected


def _reason(field: str) -> str:
    """Why the guardrail does not admit a field (D-024: exact choices only - never lossy, never a result
    change; ARCH 4.2: tiles, rows, threads, pipeline depth, worker count, bit-identical variants)."""
    if field in LOSSY:
        return "lossy (DET-6): a profile never carries a Turbo feature"
    if field == "prefill_gemm":
        return "a GEMM backend can round differently - not a bit-identical choice; it stays in the engine's own prefill-tune.txt"
    return "a non-tuning field"


def _settings_of(driver_family: str, result: dict) -> dict:
    """The measurement's kept settings as {profile field: (source key, raw value)}: the old tools' own
    output shape, each value as the measurement wrote it."""
    out = {}
    if driver_family == "strata":
        for k, v in (result.get("settings") or {}).items():
            if k in STRATA_FLAGS:
                out[STRATA_FLAGS[k]] = (k, v)
    elif driver_family == "glm":
        for k, v in (result.get("settings") or {}).items():
            if k in GLM_ENVS:
                out[GLM_ENVS[k]] = (k, v)
    elif driver_family == "ds4-tp":
        args = result.get("args") or {}
        if args.get("--tp") is not None:
            out["tp"] = ("--tp", args["--tp"])
        if args.get("--cpu-threads") is not None:
            out["cpu_threads"] = ("--cpu-threads", args["--cpu-threads"])
    elif driver_family == "mm3-prefill":
        if (result.get("chunk") or 0) > 0:
            out["chunk"] = ("chunk", result["chunk"])
        if result.get("gemm") is not None:
            out["prefill_gemm"] = ("gemm", result["gemm"])   # never calibratable: the guardrail names it
    return out


def _evidence_of(driver_family: str, result: dict, date: str, build_stamp: str, driver_major) -> dict:
    """The measured numbers the old report already has, flat (ARCH 4.2's evidence: a few numbers)."""
    rep = result.get("report") or {}
    base: dict = {}
    if driver_family == "strata":
        solo = rep.get("tok_s")
        base = {"solo": solo, "gain": _strata_gain(rep, result)}
    elif driver_family == "glm":
        solo = rep.get("tok_s")
        own = _median((rep.get("share_sweep") or {}).get("own"))
        base = {"solo": solo, "own": own or None, "gain": _gain(solo, own)}
    elif driver_family == "ds4-tp":
        solo, own = rep.get("tok_s"), rep.get("own_tok_s")
        base = {"decode": solo, "own_decode": own, "read": rep.get("prompt_tok_s"),
                "gain": _gain(solo, own)}
    elif driver_family == "mm3-prefill":
        solo, own = result.get("tok_s"), result.get("default_tok_s")
        base = {"read": solo, "default_read": own, "tokens": result.get("tokens"),
                "gain": _gain(solo, own)}
    return _evidence(base, date, build_stamp, driver_major)


def _strata_gain(rep: dict, result: dict) -> float | None:
    """The chosen (pcie_frac, spec_min_p) pair's speed over the product default's, from the interleaved
    re-measurement the old tool already made (report.confirm), or None when it did not measure one.  The
    confirm keys are the floats' own reprs ("0.2/0.7"), as measure() wrote them; the settings are the
    same floats formatted "0.20" - both sides go through number() so they meet."""
    solo = rep.get("tok_s")
    confirm = rep.get("confirm") or {}
    dflt = rep.get("default") or {}
    if not confirm or not solo:
        return None
    d_key = f"{number(dflt.get('pcie_frac'))}/{number(dflt.get('spec_min_p'))}"
    settings = result.get("settings") or {}
    pcie = number(settings.get("--pcie-frac", dflt.get("pcie_frac")))
    minp = number(settings.get("--spec-min-p", dflt.get("spec_min_p")))
    c_key = f"{pcie}/{minp}"
    if c_key not in confirm or d_key not in confirm:
        return None
    return _gain(_median(confirm[c_key]), _median(confirm[d_key]))


# ---- the file: path, device block, probes, render, write, validate ----------------------------------------

def profile_dir() -> Path:
    """Where machine profiles live: var/tuning/<device-key>.toml (CFG-6); var/ is git-ignored."""
    return ROOT / "var" / "tuning"


def profile_path(directory: Path, key: str) -> Path:
    """The profile file of a device key: the key's colons become underscores in the file NAME (Windows
    filenames carry none); the key itself is kept in the file's device block."""
    return Path(directory) / (key.replace(":", "_") + ".toml")


def current_tuning_abi() -> str:
    """The tuning ABI this tree mints (CFG-6, S-16): the generated table's kTuningAbi once the kernel
    registry and the field definitions exist and tools/gen_tuning_table.py emits it; "pending" until then
    (the generator deliberately mints nothing today - see the module's PENDING_ABI note)."""
    try:
        text = TUNING_HEADER.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return PENDING_ABI
    m = re.search(r'kTuningAbi\w*\s*(?:\[\s*\])?\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else PENDING_ABI


def driver_major(text: str | None = None, path: str = "/proc/driver/nvidia/version") -> int | None:
    """The NVIDIA driver's major version, read from procfs (no nvidia-smi, no card touched); None where
    there is no such file (a non-CUDA host, a container without the driver): a profile's driver is then
    not compared, with one line (validate_profile)."""
    if text is None:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
    m = re.search(r"Kernel Module\s+(\d+)", text)
    return int(m.group(1)) if m else None


def host_cpu(path: str = "/proc/cpuinfo") -> str:
    """The host CPU's name, read from procfs (fallback: platform's own); "unknown" where neither has one."""
    try:
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def drm_nvidia_cards(path: str = "/sys/class/drm") -> list[tuple[str, str]]:
    """(vendor, device) of every NVIDIA card the DRM sysfs shows - CPU-only identity facts, no driver
    loaded.  Empty where sysfs shows none (a container, Windows, WSL2)."""
    out = []
    base = Path(path)
    if not base.is_dir():
        return out
    for card in sorted(p for p in base.iterdir() if re.fullmatch(r"card\d+", p.name)):
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text().strip()
            device = (dev / "device").read_text().strip()
        except OSError:
            continue
        if vendor == "0x10de":
            out.append((vendor.lower(), device.lower()))
    return out


def card_set_key(cards: list[tuple[str, str]], model: str = "machine") -> str:
    """The synthesized device key of a card set (CFG-6: one profile per card set): one card "nv:10de:1eb8", the
    same card N times "nv:10de:1eb8x4", a mixed set its sorted kinds joined "nv:10de:1b38+10de:1eb8x3"; no card
    sysfs shows (a container, Windows, WSL2) "unknown:<model>"."""
    if not cards:
        return f"unknown:{model}"
    counts: dict[str, int] = {}
    for vendor, device in cards:
        kind = f"{vendor[2:] if vendor.startswith('0x') else vendor}:{device[2:] if device.startswith('0x') else device}"
        counts[kind] = counts.get(kind, 0) + 1
    return "nv:" + "+".join(k + (f"x{n}" if n > 1 else "") for k, n in sorted(counts.items()))


def machine_key(cfg: dict | None = None, *, probe: bool = True) -> str:
    """The device key a profile is filed under and looked up by - ONE rule for the driver's writer and the load's
    reader (P11 item 4): the config's own device block's key, else the card set's synthesized key (card_set_key,
    from sysfs alone).  A calibration run with --device KEY files under KEY: the config's device block must name
    the same key for the load to find it (the driver says so when it writes)."""
    cfg = cfg or {}
    own = (cfg.get("device") or {}).get("key")
    if own:
        return str(own)
    return card_set_key(drm_nvidia_cards() if probe else [], str(cfg.get("model_name") or "machine"))


def device_block(cfg: dict | None = None, *, key: str | None = None, name: str | None = None,
                 driver_major_: int | None = None, host_cpu_: str | None = None, probe: bool = True,
                 say=print) -> dict:
    """The profile's device block (ARCH 4.2): an explicit argument wins, then the config's own "device"
    block, then CPU-only probes (procfs/sysfs), then a synthesized key that says it is one.  A calibration
    on a card machine should name the machine (--device, or the config's device block) so the key is the
    exact one CFG-6 means; a synthesized key still keys the file, and one line says it was synthesized."""
    cfg = cfg or {}
    own = cfg.get("device") or {}
    key = key or own.get("key")
    name = name or own.get("name")
    dmaj = driver_major_ if driver_major_ is not None else own.get("driver_major")
    cpu = host_cpu_ or own.get("host_cpu")
    synthesized = False
    if not key:
        synthesized = True
        key = machine_key(cfg, probe=probe)
    if not name:
        name = "unknown"
    if dmaj is None and probe:
        dmaj = driver_major()
    if not cpu:
        cpu = host_cpu() if probe else "unknown"
    if synthesized:
        say(f"  device identity synthesized ({key}): the profile is keyed on it; on the calibrated machine "
            "name it (--device, or the config's device block) for the exact CFG-6 key")
    return {"key": key, "name": name, "driver_major": dmaj, "host_cpu": cpu}


def made_by(tool_version: str | None = None, date: str | None = None, build_stamp: str = "none",
            tuning_abi: str | None = None) -> dict:
    """The profile's made_by block (ARCH 4.2): the tool, the date, the build stamp (bug reports only) and
    the tuning ABI the validity is keyed on (S-16)."""
    if tool_version is None:
        try:
            tool_version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        except OSError:
            tool_version = "unknown"
    return {"tool": f"saguaro calibrate {tool_version}", "date": date or time.strftime("%Y-%m-%d"),
            "build_stamp": build_stamp, "tuning_abi": tuning_abi or current_tuning_abi()}


def build_stamp_of(exe: str | None = None) -> str:
    """The engine's build stamp (BLD-2), recorded for bug reports only: the stamp file the build wrote
    beside the engine, via tools/build_stamp.py's own reader; "none" where there is no engine or no stamp."""
    if not exe:
        return "none"
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import build_stamp as BS
        rec = BS.stamp_record_for(Path(str(exe)))
        return str((rec or {}).get("stamp") or "none")
    except Exception:                                     # noqa: BLE001 - a stamp is informational only
        return "none"


# ---- render / write / load ----------------------------------------------------------------------------------

def _toml_str(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _toml_key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else _toml_str(k)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return _toml_str(v)


def _inline(d: dict) -> str:
    items = [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in d.items() if v is not None]
    return "{ " + ", ".join(items) + " }"


def render(device: dict, made_by_: dict, rows: list) -> str:
    """The profile's TOML text (ARCH 4.2's shape): deterministic - the device and made_by blocks' own
    order, the rows sorted by (family, quant), each row's values and evidence in insertion order."""
    out = ["# The machine tuning profile - written by tools/calibrate_driver.py (CFG-6, ARCH 4.2).",
           "# The load reads it beside the compiled tuning table: exact choices only, evidence per entry;",
           "# a stale tuning_abi or driver major ignores it with one line until `saguaro calibrate` runs",
           "# again (S-16).  Do not edit by hand: promotion into the compiled tables is a reviewed edit.",
           f"schema = {SCHEMA}",
           f"device = {_inline({k: device.get(k) for k in ('key', 'name', 'driver_major', 'host_cpu')})}",
           f"made_by = {_inline({k: made_by_.get(k) for k in ('tool', 'date', 'build_stamp', 'tuning_abi')})}"]
    for row in sorted(rows, key=lambda r: (str(r.get("family")), str(r.get("quant")))):
        out += ["", "[[row]]", f"family = {_toml_str(row.get('family', ''))}",
                f"quant = {_toml_str(row.get('quant', ''))}",
                f"values = {_inline(row.get('values') or {})}",
                f"evidence = {_inline(row.get('evidence') or {})}"]
    return "\n".join(out) + "\n"


def load_profile(path) -> dict | None:
    """A profile file as data, or None where it is missing, unreadable or not TOML of schema 1 (the caller
    says which in one line; the writer starts fresh, the resolver ignores it)."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return None
    return data if data.get("schema") == SCHEMA else None


def validate_profile(data: dict | None, *, tuning_abi: str | None = None, driver_major_cur=None,
                     path=None) -> tuple[bool, list, list]:
    """(usable, kept rows, one-line-per-item notes): whether this tree may use a parsed profile, which of
    its rows survive the guardrails, and the lines the load logs (CFG-6, D-024, S-16).

    The file is ignored - with one line - when its schema is not 1, when its tuning ABI or its driver major
    differs from this tree's (a mismatch means re-calibrate; S-16 amended D-024's "another build" clause:
    the ABI, not the build stamp, decides), or when it carries no device key.  A row naming a field the
    guardrails do not admit - a lossy key (DET-6), a non-tuning field, an unknown family - is rejected with
    one line; the rest still applies (ARCH 4.2).  `driver_major_cur` None and the probe finding no driver:
    the profile's driver is not compared, with one line."""
    if data is None:
        return False, [], [f"{path or 'the profile'}: missing or not a schema-{SCHEMA} profile: ignored"]
    if data.get("schema") != SCHEMA:
        return False, [], [f"{path or 'the profile'}: schema {data.get('schema')!r} is not {SCHEMA}: "
                           "ignored until re-calibrated (CFG-6)"]
    lines: list[str] = []
    device = data.get("device") or {}
    if not device.get("key"):
        return False, [], [f"profile of {device.get('name') or '?'}: no device key: ignored"]
    abi = tuning_abi or current_tuning_abi()
    want = (data.get("made_by") or {}).get("tuning_abi")
    if want != abi:
        return False, [], [f"profile {device['key']}: tuning ABI {want!r} is not this tree's {abi!r}: "
                           "ignored with one line until re-calibrated (CFG-6, S-16)"]
    dmaj = driver_major_cur
    if dmaj is None:
        dmaj = driver_major()
    if dmaj is None:
        lines.append(f"profile {device['key']}: no driver version readable here: the profile's driver "
                     f"({device.get('driver_major')}) is not compared")
    elif device.get("driver_major") != dmaj:
        return False, [], [f"profile {device['key']}: driver major {device.get('driver_major')} is not "
                           f"this machine's {dmaj}: ignored with one line until re-calibrated (CFG-6)"]
    kept = []
    for row in data.get("row") or []:
        family = row.get("family")
        fields = (row.get("values") or {})
        if family not in CALIBRATABLE:
            lines.append(f"profile {device['key']}: row family {family!r} is not a known engine family: "
                         "rejected, the rest still applies")
            continue
        bad = [k for k in fields if k in LOSSY or k not in CALIBRATABLE[family]]
        if bad:
            lines.append(f"profile {device['key']}: row {family}/{row.get('quant')}: "
                         + "; ".join(f"{k} ({_reason(k)})" for k in bad)
                         + " - rejected, the rest still applies (D-024)")
            continue
        kept.append(row)
    return True, kept, lines


def write_profile(directory, device: dict, made_by_: dict, rows: list, *, say=print) -> Path:
    """Write (or update) this machine's profile: the new rows replace the file's rows of the same
    (family, quant); the others are kept - but only the ones that pass the same guardrails a load applies
    (a row the guardrails reject never survives a rewrite).  An unreadable or stale-schema file is
    replaced, with one line.  Atomic: a half-written profile is never what a load finds."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = profile_path(directory, device["key"])
    old = load_profile(path)
    keep = []
    if old is not None:
        _usable, kept, lines = validate_profile(old, path=str(path))
        for line in lines:
            say(f"  {line}")
        replaced = {(r.get("family"), r.get("quant")) for r in rows}
        keep = [r for r in kept if (r.get("family"), r.get("quant")) not in replaced]
    elif path.exists():
        say(f"  {path}: not a readable schema-{SCHEMA} profile: it is replaced by this calibration")
    text = render(device, made_by_, keep + list(rows))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path

# ---- the load: the reader half (P11 item 4; D-024, CFG-4, CFG-6) -------------------------------------------
# The resolve order at load: compiled tuning row < machine profile < overrides (the config's own args and the
# environment's keys).  Per engine family whose load reads the profile: profile field -> (the engine flag the
# value rides, the environment key the engine reads as that flag's fallback, or None).  The QFN engine is the
# one wired today (serve/qfn_engine.py's engine_args); a family not listed here keeps its rows unread.
LOAD_FIELDS = {
    "qfn": {"pcie_frac": ("--pcie-frac", None), "spec_min_p": ("--spec-min-p", None),
            "cpu_workers": ("--pool-workers", None), "prefill_pipe": ("--prefill-pipe", "SAGUARO_PREFILL_PIPE")},
}


def compiled_row(family: str) -> dict:
    """The compiled tuning row's values for a family's profile fields (None: the engine's own choice).  The
    generated tuning table carries no values yet (include/saguaro/config/tuning_table_generated.hpp), so the
    row is the product defaults the calibration measures against: the strata family's DEFAULTS."""
    if family != "qfn":
        return {f: None for f in LOAD_FIELDS.get(family, {})}
    from .strata import DEFAULTS
    out = {f: None for f in LOAD_FIELDS["qfn"]}
    for flag, value in DEFAULTS.items():
        if flag in STRATA_FLAGS:
            out[STRATA_FLAGS[flag]] = number(value)
    return out


def ignore_machine_profile(cfg: dict) -> bool:
    """CFG-6's one setting that ignores profiles (config/settings.toml's ignore_machine_profile): the config's
    "settings" block, or the key at the config's top level.  The release gate sets it."""
    cfg = cfg or {}
    return cfg.get("ignore_machine_profile") is True or (cfg.get("settings") or {}).get("ignore_machine_profile") is True


def fmt(v) -> str:
    """A profile value as the engine's arg text: 3 -> "3", 0.35 -> "0.35", 1536.0 -> "1536"."""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    return repr(v) if isinstance(v, float) else str(v)


def _arg_value(args: list, flag: str):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def overrides_of(family: str, args: list, env: dict) -> tuple[dict, dict]:
    """The override tier above the profile (CFG-4): what the config's args or the environment already name for a
    profile field - {field: value} and {field: "config" | "env"} for the load line."""
    over, where = {}, {}
    for field, (flag, env_name) in LOAD_FIELDS.get(family, {}).items():
        v = _arg_value(args, flag)
        if v is not None:
            over[field], where[field] = number(v), "config"
        elif env_name and env.get(env_name) is not None:
            over[field], where[field] = number(env.get(env_name)), "env"
    return over, where


def resolve(compiled: dict, profile_values: dict | None, overrides: dict) -> tuple[dict, dict]:
    """(values, sources) per field, most specific wins: an override, then the machine profile (D-024/r2-Q7: it
    wins over the compiled row), then the compiled row."""
    values, sources = {}, {}
    for field in compiled:
        if field in overrides:
            values[field], sources[field] = overrides[field], "override"
        elif profile_values and profile_values.get(field) is not None:
            values[field], sources[field] = profile_values[field], "profile"
        else:
            values[field], sources[field] = compiled[field], "compiled"
    return values, sources


def _load_line(field, value, compiled, evidence, override=None) -> str:
    """D-024's load line: the value, the compiled value, the date, the gain - or who overrode the profile."""
    date = evidence.get("date") or "?"
    if override:
        return f"{field}={fmt(value)} ({override}; profile {date} not applied)"
    gain = evidence.get("gain")
    g = f", {float(gain) * 100:+.1f} %" if isinstance(gain, (int, float)) and not isinstance(gain, bool) else ""
    c = "the engine's own" if compiled is None else fmt(compiled)
    return f"{field}={fmt(value)} (compiled {c}; profile {date}{g})"


def tuning_args(family: str, cfg: dict, args: list, *, directory=None, environ=None, probe: bool = True,
                tuning_abi: str | None = None, driver_major_cur=None, repeatable: bool = False,
                say=print) -> list:
    """The engine's args with this machine's profile applied at load: the file the driver wrote for this card set
    (machine_key - the writer's own rule) is checked by validate_profile (schema, tuning ABI + driver major,
    S-16: a stale one is ignored with one line; the guardrails row by row) and its row for (family, this
    config's quant) resolved between the compiled row and the overrides.  Each field the row names is said with
    the source that set it; a profile value rides the field's flag.  No file for this card set: silent, the
    args unchanged.  ignore_machine_profile: one line, the compiled row.  --repeatable pins what a profile would
    move: left alone.  Returns a new list."""
    cfg = cfg or {}
    if family not in LOAD_FIELDS:
        return list(args)
    directory = profile_dir() if directory is None else Path(directory)
    path = profile_path(directory, machine_key(cfg, probe=probe))
    if not path.is_file() or repeatable:
        return list(args)
    if ignore_machine_profile(cfg):
        say(f"[saguaro] machine profile {path.name}: ignored (ignore_machine_profile: the compiled row runs)")
        return list(args)
    ok, rows, lines = validate_profile(load_profile(path), tuning_abi=tuning_abi,
                                       driver_major_cur=driver_major_cur, path=str(path))
    for line in lines:
        say(f"[saguaro] machine profile: {line}")
    if not ok:
        return list(args)
    quant = quant_of(cfg)
    row = next((r for r in rows if r.get("family") == family and r.get("quant") == quant), None)
    if row is None:
        return list(args)
    env = dict(os.environ) if environ is None else dict(environ)
    env.update({str(k): str(v) for k, v in (cfg.get("env") or {}).items()})
    compiled = compiled_row(family)
    over, where = overrides_of(family, args, env)
    values, sources = resolve(compiled, row.get("values") or {}, over)
    evidence = row.get("evidence") or {}
    out = list(args)
    for field in row.get("values") or {}:
        if field not in compiled or values.get(field) is None:
            continue
        if sources[field] == "profile":
            out += [LOAD_FIELDS[family][field][0], fmt(values[field])]
            say("[saguaro] tuning: " + _load_line(field, values[field], compiled[field], evidence))
        else:
            say("[saguaro] tuning: " + _load_line(field, values[field], compiled[field], evidence,
                                                  override=where.get(field, "config")))
    return out
