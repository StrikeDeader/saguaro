#!/usr/bin/env python3
"""tools/gate_plan_precheck.py - the pre-tag check (gate-plan-precheck, Ken 12-19): every host's production
configs against the CANDIDATE's planner, before any tag.  Why: the beta.8 gate round lost mangonel to an
update stop - the new planner called its 16 x 1M config invalid - that a minute of CPU work would have
caught.  This is that minute, over every host, before the tag.

    python3 tools/gate_plan_precheck.py <candidate engine> [--install DIR] [--hosts a,b,c] [--timeout N]

For each host - mangonel local; mortar, paul, mac over ssh (the ssh alias is the host's name, the owner's
~/.ssh/config, as tools/release_gate.py's; --hosts overrides the list) - it reads, read-only:
  - the production configs: the stock install's saguaro-*/maya-*.json (config_names' rules: the sidecars
    and the non-configs out by name and by content);
  - the host's facts: the host's own installed engine's --dump-facts when it has one (the config's "exe"
    names it), else a probe on the host - nvidia-smi / the AMD cards' sysfs figures, sysctl, /proc/meminfo,
    the NUMA node meminfo, the TTM pages_limit.  No GPU process either way: driver queries and file reads.
and runs the CANDIDATE's planner LOCALLY on each: `<engine> --plan --settings-file <config> --json --facts
<facts>` - the recorded facts stand in for the probe (engines/qfn's --facts), so the candidate answers
another host's plan on this one.  It never loads a model and never touches a GPU process.

One line per config, with the numbers: valid / over-allocated (warns, the update goes on - D-041, the
beta.9 rule) / invalid (the update would stop).  Exit 1 if any config would stop an update, 2 if any host
or config could not be checked (an unreachable host, no facts, a config the candidate cannot read - a
remote host's model files are read from the paths its config names and may not resolve on this host), 0
when every config answered and none would stop.

--collect is the collector half, run ON the host whose configs and facts are collected: this tool runs
itself that way - locally for mangonel, `ssh <host> python3 - --collect` for the others, the file's own
text on ssh's stdin.  The collector is stdlib-only and self-contained (it must run on a bare host); its
stdout is one JSON document, everything else goes to stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = "/opt/llm/saguaro"          # the stock install (tools/release_gate.py's PRODUCTION)
# The hosts (the plan: "mangonel local; mortar, paulish, mac via ssh"): mangonel is read and run locally,
# the others over ssh - the ssh alias is the host's name (the owner's ~/.ssh/config, as release_gate.py's;
# release_gate and p3_exit name Paul's box "paul" - the plan's "paulish" is that box).  --hosts overrides.
HOSTS = ("mangonel", "mortar", "paul", "mac")
LOCAL = "mangonel"
# config_names' name rules (tools/config_names.py; the collector copies them so it stays stdlib-only)
NEW, OLD = "saguaro-", "maya-"
SIDECAR_SUFFIXES = (".shared-settings.json", ".turbo.json", ".conv-sessions.json")
NOT_CONFIGS = ("saguaro-bench.json", "maya-bench.json")
CONFIG_RE = re.compile(r"^(?:" + re.escape(NEW) + "|" + re.escape(OLD) + r")[^/\\]+\.json$")
GIB = 1 << 30


# ---- the config list (config_names' rules, stdlib-only) ------------------------------------------
def is_config_name(name: str) -> bool:
    return bool(CONFIG_RE.match(name)) and not name.endswith(SIDECAR_SUFFIXES) and name not in NOT_CONFIGS


def is_config_text(text: str) -> bool:
    """A config's own content: a JSON object carrying the engine ("exe") or its arguments ("args") - the
    sidecars and the stray jsons beside them carry neither (config_names._is_config_content)."""
    try:
        data = json.loads(text)
    except ValueError:
        return False
    return isinstance(data, dict) and ("exe" in data or "args" in data)


def list_configs(install: Path) -> list:
    """The install's production configs, the new name winning over the old one of the same model
    (config_names.list_configs).  A missing folder is [] - nothing to check, the build-log step's rule."""
    found = []
    for pattern in (NEW + "*.json", OLD + "*.json"):
        for p in sorted(install.glob(pattern)):
            if not is_config_name(p.name):
                continue
            try:
                text = p.read_text(encoding="utf-8-sig")
            except OSError:
                continue
            if is_config_text(text):
                found.append((p.name, text))
    seen_new = {n[len(NEW):-len(".json")] for n, _ in found if n.startswith(NEW)}
    return [(n, t) for n, t in found
            if not n.startswith(OLD) or (n[len(OLD):-len(".json")]) not in seen_new]


# ---- the host's facts ------------------------------------------------------------------------------
def _meminfo_kb(text: str, key: str) -> int:
    m = re.search(r"^" + re.escape(key) + r"\s+(\d+)\s+kB", text, re.MULTILINE)
    return int(m.group(1)) * 1024 if m else 0


def _numa_nodes() -> list:
    """The per-node MemTotal shares (the engine's probe reads the same files); [] = one node or unreadable."""
    base = Path("/sys/devices/system/node")
    if not base.is_dir():
        return []
    out = []
    for d in sorted(base.glob("node[0-9]*"), key=lambda p: int(p.name[4:])):
        try:
            total = _meminfo_kb((d / "meminfo").read_text(), "MemTotal:")
        except OSError:
            return []
        if total == 0:
            return []
        out.append(total)
    return out if len(out) > 1 else []


def _cgroup_limit() -> int:
    """The container's memory limit in bytes (0 = none): the cgroup v2 file, else v1's ("max" = none)."""
    for path, textual in (("/sys/fs/cgroup/memory.max", "max"), ("/sys/fs/cgroup/memory/memory.limit_in_bytes", None)):
        try:
            raw = Path(path).read_text().strip()
        except OSError:
            continue
        if raw == textual:
            return 0
        try:
            v = int(raw)
        except ValueError:
            continue
        return v if 0 < v < (1 << 62) else 0
    return 0


def _ttm_limit() -> int:
    """The ROCm TTM pages_limit in bytes (the engine's probe reads the same two files; 0 = not ROCm)."""
    for path in ("/sys/module/ttm/parameters/pages_limit", "/sys/module/amdgpu/parameters/pages_limit"):
        try:
            pages = int(Path(path).read_text().strip().split()[0])
        except (OSError, ValueError, IndexError):
            continue
        if pages > 0:
            return pages * os.sysconf("SC_PAGE_SIZE")
    return 0


def _pci_numa(sysfs_path: str) -> int:
    """The NUMA node of a PCI device's sysfs directory (-1 = unknown), the engine's numa_place's figure."""
    try:
        return int((Path(sysfs_path) / "numa_node").read_text().strip())
    except (OSError, ValueError):
        return -1


def _nvidia_cards() -> list:
    """The NVIDIA cards from nvidia-smi (read-only driver query, no CUDA context): each card's total and
    usable bytes (MiB figures), its arch ("sm_75" from compute_cap when the driver reports one) and NUMA
    node.  [] when nvidia-smi is absent or refuses."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    # compute_cap and pci.bus_id are the newer driver's; an older one refuses the whole query, so the
    # full one runs first and the bare one (the planner's two figures) is the fallback
    out = ""
    for query in ("index,memory.total,memory.used,compute_cap,pci.bus_id",
                  "index,memory.total,memory.used"):
        try:
            out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        if out.strip():
            break
    cards = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            total_mib, used_mib = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        card = {"vram_bytes": total_mib * 1024 * 1024, "usable_bytes": (total_mib - used_mib) * 1024 * 1024,
                "arch": "", "numa_node": -1}
        if len(parts) > 3 and parts[3]:
            try:
                major, _, minor = parts[3].partition(".")
                card["arch"] = "sm_" + major + minor
            except (ValueError, IndexError):
                pass
        if len(parts) > 4 and parts[4]:
            # the bus id arrives domain-padded ("00000000:01:00.0"); sysfs spells it "0000:01:00.0"
            bus = parts[4]
            if bus.startswith("00000000:"):
                bus = "0000:" + bus[8:]
            card["numa_node"] = _pci_numa("/sys/bus/pci/devices/" + bus)
        cards.append(card)
    return cards


def _amd_cards() -> list:
    """The AMD cards from the DRM sysfs (mem_info_vram_total/_used - the driver's own figures, read-only);
    [] when there are none.  The arch stays "" without rocm-smi's product table (the record only)."""
    cards = []
    for card_dir in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        dev = card_dir / "device"
        try:
            total = int((dev / "mem_info_vram_total").read_text().strip())
            used = int((dev / "mem_info_vram_used").read_text().strip())
        except (OSError, ValueError):
            continue
        cards.append({"vram_bytes": total, "usable_bytes": max(total - used, 0), "arch": "",
                      "numa_node": _pci_numa(str(dev.resolve()))})
    return cards


def probe_facts() -> tuple:
    """The host's facts without the engine (the plan's fallback probe: nvidia-smi / rocm-smi figures,
    sysctl and /proc/meminfo).  Returns (facts dict, notes) - facts is None when nothing usable was
    read.  Best-effort by design: a figure the host does not report stays 0/empty (the planner's own
    convention - an unreadable term does not bind), and the notes say what is missing."""
    notes = []
    facts = {"schema": 1, "devices": [], "ram_bytes": 0, "mem_available_bytes": 0, "cgroup_limit_bytes": 0,
             "node_bytes": [], "ttm_pinned_limit_bytes": 0, "ttm_margin_bytes": 0, "unified": False}
    try:
        meminfo = Path("/proc/meminfo").read_text()
        facts["ram_bytes"] = _meminfo_kb(meminfo, "MemTotal:")
        facts["mem_available_bytes"] = _meminfo_kb(meminfo, "MemAvailable:")
    except OSError:
        pass
    facts["node_bytes"] = _numa_nodes()
    facts["cgroup_limit_bytes"] = _cgroup_limit()
    facts["ttm_pinned_limit_bytes"] = _ttm_limit()
    if sys.platform == "darwin":
        # the Mac: the pool IS the RAM (hw.memsize); the engine's --dump-facts reads the real working-set
        # size and the OS allowance - the probe's metal block is best-effort (the notes say so)
        try:
            pool = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                      timeout=30).stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pool = 0
        if pool <= 0:
            return None, ["the Mac's memory pool could not be read (sysctl hw.memsize)"]
        wired_mib = 0
        try:
            wired_mib = int(subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True,
                                           text=True, timeout=30).stdout.strip() or 0)
        except (OSError, ValueError, subprocess.SubprocessError):
            wired_mib = 0
        facts["ram_bytes"] = pool
        facts["unified"] = True
        facts["metal"] = {"pool_bytes": pool, "os_allowance_bytes": 0,
                          "recommended_max_working_set_bytes": 0, "wired_limit_bytes": wired_mib * 1024 * 1024}
        notes.append("the probe's Metal figures are best-effort (no working-set size, no OS allowance): "
                     "the host's own engine's --dump-facts is the real record")
        return facts, notes
    facts["devices"] = _nvidia_cards() or _amd_cards()
    if not facts["devices"]:
        notes.append("no card figures read (nvidia-smi and the AMD sysfs both absent)")
    else:
        if any(c["arch"] == "" for c in facts["devices"]):
            notes.append("a card's arch is not recorded (the driver query did not report one)")
    if facts["ram_bytes"] == 0:
        return None, notes + ["no MemTotal read (/proc/meminfo)"]
    return facts, notes


def engine_facts(exe: str) -> tuple:
    """The host's own installed engine's --dump-facts (the plan's first source): (facts, None) on success,
    (None, why) when the engine is absent, refuses the flag (an older engine) or cannot read the facts."""
    if not exe or not os.path.isabs(exe):
        return None, "the config names no engine path"
    if not os.access(exe, os.X_OK):
        return None, f"{exe} is not executable here"
    try:
        run = subprocess.run([exe, "--dump-facts"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"{exe} --dump-facts could not run: {e}"
    if run.returncode != 0:
        return None, f"{exe} --dump-facts refused (exit {run.returncode}: {run.stderr.strip().splitlines()[-1] if run.stderr.strip() else 'no reason'})"
    try:
        facts = json.loads(run.stdout)
    except ValueError:
        return None, f"{exe} --dump-facts did not print JSON"
    err = facts_error(facts)
    return (None, err) if err else (facts, None)


def facts_error(facts) -> str:
    """The recorded facts' own check - the engine's --facts reader's rules (recorded_facts.hpp), so a bad
    file is named here instead of failing the candidate's run.  "" when the facts are usable."""
    if not isinstance(facts, dict):
        return "the facts are not a JSON object"
    cards = facts.get("devices")
    if cards is None or not isinstance(cards, list):
        return "the facts carry no devices list"
    unified = bool(facts.get("unified"))
    if not unified:
        if not cards:
            return "the facts have no device lines and no metal block: nothing to plan against"
        for i, c in enumerate(cards):
            if not isinstance(c, dict) or not isinstance(c.get("vram_bytes"), int) or c["vram_bytes"] < 0:
                return f"the facts' devices[{i}] has no vram_bytes"
            node = c.get("numa_node", -1)
            nodes = facts.get("node_bytes") or []
            if isinstance(node, int) and node >= 0 and nodes and node >= len(nodes):
                return f"the facts' devices[{i}] names a NUMA node past the node list"
    ram = facts.get("ram_bytes")
    if not isinstance(ram, int) or ram <= 0:
        return "the facts name no ram_bytes (MemTotal)"
    nodes = facts.get("node_bytes")
    if nodes is not None:
        if not isinstance(nodes, list) or any(not isinstance(b, int) or b < 0 for b in nodes):
            return "the facts' node_bytes are malformed"
        if sum(nodes) > ram:
            return "the facts' node shares exceed ram_bytes (MemTotal)"
    if unified:
        metal = facts.get("metal")
        if not isinstance(metal, dict):
            return "the facts say unified but carry no metal block"
        for key in ("pool_bytes", "os_allowance_bytes", "recommended_max_working_set_bytes"):
            if not isinstance(metal.get(key), int) or metal[key] < 0:
                return f"the facts' metal block has no {key}"
    return ""


# ---- the verdict lines ----------------------------------------------------------------------------
def classify(verdict) -> str:
    """The candidate planner's verdict for one config, as the update treats it (saguaro.py's
    plan_only_overallocated, D-041): "valid", "over-allocated" (invalid, but every card holds its share -
    the update warns and goes on) or "invalid" (the update would stop)."""
    if not isinstance(verdict, dict):
        return "unchecked"
    if verdict.get("valid"):
        return "valid"
    devices = verdict.get("devices") or []
    if verdict.get("overallocated") and all(d.get("ok", False) for d in devices):
        return "over-allocated"
    return "invalid"


def gib(bytes_: int) -> str:
    return f"{bytes_ / GIB:.2f} GiB"


def verdict_line(host: str, name: str, verdict) -> str:
    """One line per config, with the numbers: what the verdict is and what the update does with it."""
    kind = classify(verdict)
    if kind == "valid":
        g = verdict.get("guarantee") or {}
        return f"{host}/{name}: valid - guaranteed {g.get('conversations')} x {g.get('context')}"
    parts = []
    conf, guar = verdict.get("configured") or {}, verdict.get("guaranteed") or {}
    if conf and guar:
        parts.append(f"configured {conf.get('g')} x {conf.get('context')}, guaranteed {guar.get('g')} x "
                     f"{guar.get('context')}")
    short = verdict.get("shortfall_bytes")
    if isinstance(short, int):
        term = f" ({verdict['largest_term']})" if verdict.get("largest_term") else ""
        parts.append(f"short {gib(short)}{term}")
    for entry in verdict.get("short_by") or []:
        if isinstance(entry, dict):
            parts.append(f"{gib(entry.get('bytes', 0))} {entry.get('where', '?')}")
    tail = ("the update goes on with the warning (D-041)" if kind == "over-allocated"
            else "the update would stop")
    body = ", ".join(parts) if parts else "the verdict carries no numbers"
    return f"{host}/{name}: {kind} - {body} - {tail}"


def plan_verdict(stdout: str):
    """The verdict from the candidate's --plan --json answer: the whole stdout when that is the JSON
    itself, else the first line that is a JSON object with a "valid" key (the engine may say other things
    beside it).  None when no line is a verdict."""
    text = (stdout or "").strip()
    if text:
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "valid" in data:
                return data
        except ValueError:
            pass
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and "valid" in data:
            return data
    return None


def plan_command(engine: str, config: Path, facts: Path) -> list:
    """The candidate's plan run: the recorded facts stand in for the probe (engines/qfn's --facts), so the
    run is CPU-only - no driver, no GPU, no model load (the plan reads the config's model files' headers,
    which is file I/O)."""
    return [str(engine), "--plan", "--settings-file", str(config), "--json", "--facts", str(facts)]


# ---- the collector (--collect: run on the host whose configs and facts are collected) -------------
def collect(install: str) -> dict:
    """One host's document: its production configs, its facts (the installed engine's --dump-facts when
    it has one, else the probe) and how the facts were read.  Read-only: nothing is written."""
    doc = {"install": install, "configs": [], "facts": None, "facts_source": "none", "notes": []}
    install_path = Path(install)
    if not install_path.is_dir():
        doc["notes"].append(f"no production install at {install} - nothing to check")
        return doc
    doc["configs"] = [{"name": n, "text": t} for n, t in list_configs(install_path)]
    exe = ""
    for entry in doc["configs"]:
        try:
            data = json.loads(entry["text"])
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("exe"), str):
            exe = data["exe"]
            break
    if exe:
        facts, why = engine_facts(exe)
        if facts is not None:
            doc["facts"] = facts
            doc["facts_source"] = f"engine:{exe}"
            return doc
        doc["notes"].append(f"the installed engine cannot dump facts ({why}) - probing the host")
    facts, notes = probe_facts()
    doc["notes"].extend(notes)
    if facts is not None:
        doc["facts"] = facts
        doc["facts_source"] = "probe"
    return doc


# ---- the run --------------------------------------------------------------------------------------
def collect_cmd(host: str, install: str) -> tuple:
    """(argv, stdin text or None): mangonel runs the collector locally; the others over ssh
    (`ssh <host> python3 - --collect`, this file's own text on stdin - the collector is stdlib-only, so a
    bare host runs it).  The ssh alias is the host's name (the owner's ~/.ssh/config)."""
    args = [sys.executable, str(Path(__file__).resolve()), "--collect", "--install", install]
    if host == LOCAL:
        return args, None
    return (["ssh", host, "python3", "-", "--collect", "--install", install],
            Path(__file__).resolve().read_text(encoding="utf-8"))


def collect_from_host(host: str, install: str, timeout: float) -> tuple:
    """(doc, None) on success, (None, why) when the host cannot be collected."""
    cmd, stdin = collect_cmd(host, install)
    try:
        run = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"the collector could not run on {host}: {e}"
    if run.returncode != 0:
        tail = run.stderr.strip().splitlines()[-1] if run.stderr.strip() else "no reason"
        return None, f"the collector failed on {host} (exit {run.returncode}: {tail})"
    try:
        doc = json.loads(run.stdout)
    except ValueError:
        return None, f"the collector on {host} did not print JSON"
    if not isinstance(doc, dict) or "configs" not in doc:
        return None, f"the collector on {host} printed no document"
    return doc, None


def check_host(host: str, engine: str, install: str, timeout: float, work: Path, say) -> tuple:
    """One host's configs against the candidate: (n_valid, n_over, n_invalid, n_unchecked).  Prints one
    line per config (verdict_line, or the "cannot answer" line for what the candidate could not read)."""
    doc, why = collect_from_host(host, install, timeout)
    if doc is None:
        say(f"{host}: cannot check - {why}")
        return 0, 0, 0, 1
    for note in doc.get("notes") or []:
        say(f"{host}: note: {note}")
    configs = doc.get("configs") or []
    if not configs:
        say(f"{host}: no production configs in {doc.get('install', install)} - nothing to check")
        return 0, 0, 0, 0
    facts, facts_err = doc.get("facts"), ""
    if facts is not None:
        facts_err = facts_error(facts)
    host_dir = work / host
    host_dir.mkdir(parents=True, exist_ok=True)
    counts = [0, 0, 0, 0]
    for entry in configs:
        name = os.path.basename(str(entry.get("name", "")))
        if not name or name != str(entry.get("name", "")):
            say(f"{host}/{entry.get('name')}: cannot check - the config's name is not a file name")
            counts[3] += 1
            continue
        config_path = host_dir / name
        config_path.write_text(str(entry.get("text", "")), encoding="utf-8")
        if facts is None or facts_err:
            say(f"{host}/{name}: cannot answer - {'no facts could be read on the host' if facts is None else facts_err}")
            counts[3] += 1
            continue
        facts_path = host_dir / "facts.json"
        facts_path.write_text(json.dumps(facts), encoding="utf-8")
        try:
            run = subprocess.run(plan_command(engine, config_path, facts_path), capture_output=True,
                                 text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            say(f"{host}/{name}: cannot answer - the candidate's plan timed out")
            counts[3] += 1
            continue
        verdict = plan_verdict(run.stdout)
        if verdict is None:
            tail = run.stderr.strip().splitlines()[-1] if run.stderr.strip() else f"exit {run.returncode}"
            say(f"{host}/{name}: cannot answer - the candidate's planner could not read it ({tail})")
            counts[3] += 1
            continue
        kind = classify(verdict)
        say(verdict_line(host, name, verdict))
        counts[0 if kind == "valid" else 1 if kind == "over-allocated" else 2 if kind == "invalid" else 3] += 1
    return tuple(counts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collect", action="store_true",
                    help="the collector half: this host's configs and facts as one JSON document on "
                         "stdout (the tool runs itself this way, locally or over ssh)")
    ap.add_argument("--install", default=PRODUCTION, metavar="DIR",
                    help=f"the production install to read the configs and the engine from (default {PRODUCTION})")
    ap.add_argument("--hosts", default=",".join(HOSTS), metavar="a,b,c",
                    help=f"the hosts to check (default {','.join(HOSTS)}; {LOCAL} is read locally, the "
                         "others over ssh - the ssh alias is the host's name)")
    ap.add_argument("--timeout", type=float, default=300.0, metavar="SEC",
                    help="the per-host collector and the per-config plan run's timeout, seconds (default 300)")
    ap.add_argument("--work", default=None, metavar="DIR",
                    help="the work folder for the configs and facts files (default scratch/gate-plan-precheck/)")
    ap.add_argument("engine", nargs="?", help="the candidate engine (saguaro-qfn) to run the plans with")
    a = ap.parse_args(argv)

    if a.collect:
        doc = collect(a.install)
        json.dump(doc, sys.stdout)
        sys.stdout.write("\n")
        for note in doc.get("notes") or []:
            print(f"note: {note}", file=sys.stderr)
        return 0

    engine = a.engine
    if not engine:
        ap.error("name the candidate engine (saguaro-qfn)")
    if not os.path.isfile(engine) or not os.access(engine, os.X_OK):
        print(f"the candidate engine {engine} is not an executable file here", file=sys.stderr)
        return 2
    work = Path(a.work) if a.work else ROOT / "scratch" / "gate-plan-precheck"
    work.mkdir(parents=True, exist_ok=True)
    hosts = [h.strip() for h in a.hosts.split(",") if h.strip()]
    totals = [0, 0, 0, 0]
    for host in hosts:
        got = check_host(host, engine, a.install, a.timeout, work, print)
        totals = [t + g for t, g in zip(totals, got)]
    print(f"# {sum(totals)} config(s) on {len(hosts)} host(s): {totals[0]} valid, {totals[1]} over-allocated, "
          f"{totals[2]} invalid, {totals[3]} unchecked")
    if totals[2]:
        print("# an update would STOP on the invalid config(s) above - fix them before the tag")
    elif totals[3]:
        print("# the unchecked config(s) above got no answer - the update goes on as before on them, "
              "but the precheck could not clear them")
    elif totals[1]:
        print("# over-allocated is a warning, never a stop (D-041): the update goes on")
    return 1 if totals[2] else 2 if totals[3] else 0


if __name__ == "__main__":
    raise SystemExit(main())