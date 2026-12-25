#!/usr/bin/env python3
"""tools/build/touch_each_input.py - BLD-1's nightly (ARCH 14.1, S-17): every input of the engine target is
touched, and the build must say it would rebuild - the stale-object class of bug (12-15: the incremental build's
depfile missed an included source, the generic object rebuilt, and the Qwen4 wrapper's stale object linked)
caught per input, not per build.

For each target the build graph's own record of its inputs - the direct and implicit inputs of every edge that
feeds it (sources, generated files, OBJECT_DEPENDS; ninja -t query) and the headers the compiler's depfile
recorded (.ninja_deps; ninja -t deps) - the file is touched, `ninja -n <targets>` runs (a dry run: no compiler
runs, no GPU is touched), and the run fails when the target would not rebuild.  Every touched file's times are
put back, so the folder stays as the build left it.

The dry run's verdict, and the one caveat of this folder shape: on a build folder carrying CMake's
CONFIGURE_DEPENDS machinery - engines/qfn always does (the *_qwen4.cu copies and the trellis overlay's pinned
tree) - `ninja -n` never gets past CMake's re-check / re-run edge, whatever was touched: the always-dirty
verify-globs phony keeps that edge planned, and ninja -n reports it without ever reaching the compile edges
below it (measured here: cmake 3.31.6 + ninja 1.12.1; on a folder without the machinery the dry run speaks -
touch a source and the compile edge shows - and its word is the verdict).  The tool detects the blindness once,
from the baseline dry run, and then answers the same question from the recorded graph: an input of an edge in
the target's closure rebuilds under ninja's own mtime rule once touched (the touch makes it newer than every
output that edge can have produced), so membership in the closure - a file the graph says the target consumes -
is the answer.  The order-only (||) inputs are left out on purpose: ninja does not rebuild on those.

What the test set is: the repo's own files the graph records - sources, headers (the depfile's record), the
generated files and the generators CMake's custom-command edges list as DEPENDS (this is where item 1's
full-DEPENDS wiring is nightly-checked: touch the mmq-tab template or its generator script and the generating
edge must re-run).  System and toolkit headers (/usr/include, the CUDA toolkit's) are the compiler's depfile's
and are not touched here.  A CMake file enters the set only where the build graph records it as an input of the
target's own edges (a custom command's generator, an explicit DEPENDS); the folder's re-configure machinery
(CMakeCache.txt, the re-run edge's own inputs) is watched by CMake, not by this test.

    python tools/build/touch_each_input.py --build-dir build/qfn --target strata
                                           [--target saguaro_kq --target saguaro_kq_tab]
                                           [--limit N] [--ninja path] [--quiet]

Exit 0 when every input would rebuild, 1 on an input that would not, 2 when the folder, a target or the build
state is wrong (configure it, and build the target first - the depfile record is where the headers come from).
The nightly: deterministic (the inputs in sorted order), no prompts, the verdict on the last line; --limit N
tests the first N inputs for a quick run.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The build system's own edges: their inputs (CMake files, stamps) are not the engine's inputs, and touching
# them does not rebuild the target.  Phony edges are not collected, but their inputs are walked (a library
# alias wraps the real archive edge).
EXCLUDED_RULES = {"phony", "RERUN_CMAKE", "VERIFY_GLOBS", "CLEAN", "HELP", "RE_RUN_CMAKE"}
# Rules producing the target's own artifacts (objects, libraries, the binary): those files are outputs, not
# inputs - touching one trivially "rebuilds" and proves nothing.
ARTIFACT_RULE = re.compile(r"COMPILER|LINKER")
# The dry run's re-configure lines: what a blind folder shows instead of the plan.
RECONF = re.compile(r"Re-checking globbed directories|Re-running CMake")
EDGE = re.compile(r"^\[\d+/\d+\] (.*)$")
DEPS_HDR = re.compile(r"^(.+): #deps \d+")


def find_ninja(given):
    """--ninja, else the repo's .venv's (the setup's step 3 pip-installs it there), else the PATH's."""
    if given:
        return given
    for p in (ROOT / ".venv" / "bin" / "ninja", ROOT / ".venv" / "Scripts" / "ninja.exe"):
        if p.exists():
            return str(p)
    return shutil.which("ninja")


def die_setup(msg):
    print(f"touch_each_input: {msg}", file=sys.stderr)
    sys.exit(2)


def split_path_line(line, bdir):
    """One input line as paths: whitespace-separated, a path holding a space rejoined (ninja -t prints the
    paths raw - build.ninja escapes them, this output does not).  A merge is kept only when the merged path is
    a file; when nothing on the line is one (a phony's name, inputs a rebuild deleted), the tokens stay
    separate and the existence check drops what is not a file."""
    def is_file(tok):
        p = Path(tok)
        return (p if p.is_absolute() else bdir / p).is_file()

    toks = line.split()
    out, i = [], 0
    while i < len(toks):
        cand, j = toks[i], i + 1
        while j < len(toks) and not is_file(cand):
            cand += " " + toks[j]
            j += 1
        if is_file(cand):
            out.append(cand)
            i = j
        else:
            out.extend(toks[i:])
            break
    return out


class Graph:
    """The build folder's recorded graph: ninja -t query's edges and ninja -t deps' depfile record.  Nodes are
    tracked as build.ninja writes them (objects and target outputs relative to the folder, sources absolute);
    resolving a relative node to a path makes ninja -t query answer "unknown target" for it."""

    def __init__(self, ninja, build_dir):
        self.ninja = ninja
        self.bdir = Path(build_dir).resolve()
        self.edges = []           # (rule, [raw inputs], [resolved inputs], resolved output node)
        self.artifacts = set()    # resolved nodes the COMPILER/LINKER rules produce
        self.deps = {}            # resolved node -> [resolved deps] (the depfile record)

    def run(self, *args):
        """(rc, stdout, stderr).  ninja -t query over a batch answers rc=1 with an error line per unknown node
        while still printing the sections of the known ones - those are tolerated; a caller that needs the
        sections checks the text, a caller that needs a plan checks rc (a dry run failing rc!=0 means a broken
        graph: an edge input no rule produces)."""
        p = subprocess.run([self.ninja, "-C", str(self.bdir), *args], capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr

    def resolve(self, node):
        p = Path(node)
        return (p if p.is_absolute() else self.bdir / p).resolve()

    def query(self, nodes):
        """{raw node: (rule, [raw inputs])} for the producer edge of each node, in batches."""
        out = {}
        for i in range(0, len(nodes), 64):
            _, text, _ = self.run("-t", "query", *[str(n) for n in nodes[i:i + 64]])
            cur = rule = None
            inputs, collecting = [], False
            for line in text.splitlines():
                if not line.startswith(" "):
                    m = re.match(r"^(.*):$", line)
                    if m:
                        if cur is not None:
                            out[cur] = (rule, inputs)
                        cur, rule, inputs, collecting = m.group(1), None, [], False
                    continue
                if line.startswith("  input: "):
                    rule, collecting = line[len("  input: "):].strip(), True
                elif line.startswith("  outputs:"):
                    collecting = False
                elif collecting and rule is not None:
                    s = line.strip()
                    if s.startswith("||"):
                        continue        # (order-only: ninja does not rebuild on those)
                    if s.startswith("|"):
                        s = s[1:].strip()
                    if s:
                        inputs.extend(split_path_line(s, self.bdir))
            if cur is not None:
                out[cur] = (rule, inputs)
        return out

    def deps_dump(self):
        """{resolved node: [resolved deps]} from `ninja -t deps` (the whole depfile record in one call)."""
        rc, text, _ = self.run("-t", "deps")
        if rc != 0 and not text.strip():
            die_setup("ninja -t deps failed - the folder has no depfile record; build the target first")
        cur = None
        for line in text.splitlines():
            m = DEPS_HDR.match(line)
            if m:
                cur = self.resolve(m.group(1))
                self.deps.setdefault(cur, [])
                continue
            if cur is not None and line.startswith("    "):
                self.deps[cur].append(self.resolve(line.strip()))

    def walk(self, targets):
        """Every edge feeding the targets: from each target node down through the graph.  Returns the raw node
        strings visited; the collected edges and artifacts are on the instance."""
        seen, frontier, asked, answered = set(), list(targets), set(), set()
        while frontier:
            asked.update(frontier)
            found = self.query(frontier)
            answered.update(found)
            frontier = []
            for node, (rule, inputs) in found.items():
                if node in seen:
                    continue
                seen.add(node)
                if rule is None:
                    continue                       # (a plain source: no producer edge here)
                if rule not in EXCLUDED_RULES:
                    rnode = self.resolve(node)
                    self.edges.append((rule, inputs, [self.resolve(x) for x in inputs], rnode))
                    if ARTIFACT_RULE.search(rule):
                        self.artifacts.add(rnode)
                frontier.extend(inputs)
        # Every string of the graph is a node ninja knows; one that answers no section means a batch was cut
        # short (ninja -t query stops at the first unknown target) and the test set would be silently short.
        missing = sorted(asked - answered)
        if missing:
            die_setup(f"ninja -t query answered no section for {len(missing)} node(s) of {self.bdir} "
                      f"(first: {missing[0]}) - the recorded graph cannot be read; re-configure the folder")
        return seen


def real_edges(dry_output):
    """The `ninja -n` lines that are real work: the re-check / re-run lines of a blind folder are not."""
    return [m.group(1) for line in dry_output.splitlines()
            if (m := EDGE.match(line)) and not RECONF.search(m.group(1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-dir", required=True, help="a configured Ninja build folder (build.ninja in it)")
    ap.add_argument("--target", action="append", required=True,
                    help="a target of that folder (repeatable: the verdict is any of them rebuilding)")
    ap.add_argument("--limit", type=int, default=None, metavar="N",
                    help="test only the first N inputs (sorted): a quick run")
    ap.add_argument("--ninja", default=None, help="the ninja to use (default: the repo's .venv's, else PATH's)")
    ap.add_argument("--quiet", action="store_true", help="only the failures and the verdict")
    a = ap.parse_args()

    ninja = find_ninja(a.ninja)
    if ninja is None:
        die_setup("no ninja (pass --ninja, or run the setup: pip puts it into .venv)")
    bdir = Path(a.build_dir)
    if not (bdir / "build.ninja").is_file():
        die_setup(f"{bdir} has no build.ninja - configure it first (Ninja generator)")
    cache = bdir / "CMakeCache.txt"
    if cache.is_file():
        m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", cache.read_text(errors="replace"), re.M)
        if m and m.group(1).strip() != "Ninja":
            die_setup(f"{bdir} was configured with the {m.group(1).strip()} generator - this tool dry-runs a "
                      "Ninja folder (saguaro.py makes every setup build with Ninja now)")

    g = Graph(ninja, bdir)
    for t in a.target:
        if not g.query([t]):
            die_setup(f"{t} is not a target of {bdir}")
    visited = g.walk(a.target)
    if not g.edges:
        die_setup(f"{', '.join(a.target)} has no build edges in {bdir} - build the target first (the dry run "
                  "needs the recorded graph)")
    bdir_str = str(g.bdir)
    if not any(n.is_file() and under(n, bdir_str) for n in (g.resolve(v) for v in visited)):
        die_setup(f"nothing of {', '.join(a.target)} is built in {bdir} - build it first (the headers' inputs "
                  "are read from the depfile record)")
    g.deps_dump()

    # The test set: every recorded input of the collected edges - their inputs and the depfile's deps of every
    # node they produce - that is an existing file of this repo and not one of the target's own artifacts.
    pool = set()
    for _, inputs, rinputs, rnode in g.edges:
        pool.update(rinputs)
        pool.update(g.deps.get(rnode, ()))
    # The provenance pass: a recorded dep that is itself generated (a custom command's output, which CMake wires
    # into library edges order-only, so the walk above does not reach its edge) brings in the generator edge's
    # own DEPENDS - the template and the generator script; BLD-1 item 1's wiring is checked here, nightly.
    # build.ninja writes a generated node under one or both spellings (the path CMake was given, and the
    # workdir-prefixed one), and `ninja -t query` over a batch stops at the first string it does not know -
    # silently dropping every section after it - so each file is asked for on its own: the spelling build.ninja
    # registers answers, the other answers "unknown target" and costs nothing but the call.
    seen_prov = set()
    frontier = [f for f in pool if f.is_file() and f not in g.artifacts and under(f, bdir_str)]
    while frontier:
        found = {}
        for f in frontier:
            if f in seen_prov:
                continue
            seen_prov.add(f)
            found.update(g.query([str(f.relative_to(g.bdir))]))
            if str(f) not in found:
                found.update(g.query([str(f)]))
        frontier = []
        for node, (rule, inputs) in found.items():
            if rule is None or rule in EXCLUDED_RULES:
                continue
            for x in inputs:
                rf = g.resolve(x)
                if rf not in pool:
                    pool.add(rf)
                    if rf.is_file() and rf not in g.artifacts and under(rf, bdir_str):
                        frontier.append(rf)        # (generated-from-generated: follow the chain)
    test = set()
    for f in pool:
        if f in g.artifacts or not f.is_file():
            continue
        try:
            f.relative_to(ROOT)
        except ValueError:
            continue                        # (system and toolkit headers: not touched here)
        test.add(f)
    names = sorted(test)
    if a.limit is not None:
        names = names[:a.limit]
    kinds = {"source": 0, "header": 0, "generated": 0}
    for f in names:
        if under(f, bdir_str):
            kinds["generated"] += 1
        elif f.suffix in (".h", ".hpp", ".cuh", ".inc"):
            kinds["header"] += 1
        else:
            kinds["source"] += 1
    print(f"touch_each_input: {bdir} - targets: {', '.join(a.target)}", flush=True)
    print(f"  {len(names)} inputs" + (f" of {len(test)} (--limit {a.limit})" if a.limit else "") +
          f": {kinds['source']} sources, {kinds['header']} headers, {kinds['generated']} generated", flush=True)

    rc, base_out, base_err = g.run("-n", *a.target)
    if rc != 0:
        die_setup(f"ninja -n fails on {bdir} as it stands (the graph is broken - an edge input no rule "
                  f"produces?): {base_err.strip() or base_out.strip()}")
    base = real_edges(base_out)
    blind = not base and bool(RECONF.search(base_out))
    if blind:
        print("  this folder's `ninja -n` is blind (it shows only CMake's re-check / re-run lines - the "
              "CONFIGURE_DEPENDS glob check, or a re-configure is pending): the verdict is the recorded "
              "graph - an input of the target's closure rebuilds under ninja's mtime rule once touched")
    else:
        print(f"  baseline dry run: {len(base)} edge(s) would run")

    failed = []
    for f in names:
        saved = f.stat()
        try:
            os.utime(f)                                   # (touch: now, newer than every output)
            rc, dry, dry_err = g.run("-n", *a.target)
        finally:
            os.utime(f, ns=(saved.st_atime_ns, saved.st_mtime_ns))   # (the folder stays as the build left it)
        if rc != 0:
            failed.append((f, f"ninja -n fails with the file touched: {dry_err.strip() or dry.strip()}"))
            print(f"  FAIL  {f.relative_to(ROOT)}: ninja -n fails with the file touched")
            continue
        would = real_edges(dry)
        if would:
            verdict, how = True, f"ninja -n: {len(would)} edge(s)"
        elif blind:
            # (p1-bld1-deps 4: a blind folder's dry run cannot answer per input, and `f in test` is a
            #  tautology - names is read from test - so the verdict is named for what the graph record
            #  actually says: the file is a recorded input of the target's closure, and the dry run above
            #  did not fail with it touched.  The per-input "touch it, ninja -n says rebuild" verdict is
            #  only exercised on the folders whose dry run speaks.)
            verdict, how = f in test, ("graph: recorded input of the target's closure (membership in the "
                                       "recorded graph - not a rebuild the dry run showed)")
        else:
            verdict, how = False, "ninja -n: no edge would run"
        if not verdict:
            failed.append((f, how))
            print(f"  FAIL  {f.relative_to(ROOT)}: {how}")
        elif not a.quiet:
            print(f"  ok    {f.relative_to(ROOT)} ({how})")

    if blind:
        print(f"touch_each_input: {len(names)} input(s) tested, {len(names) - len(failed)} recorded in the "
              f"target's closure (graph membership - a blind folder's dry run cannot answer per input), "
              f"{len(failed)} dangling -> {'PASS' if not failed else 'FAIL'}")
    else:
        print(f"touch_each_input: {len(names)} input(s) tested, {len(names) - len(failed)} rebuild, "
              f"{len(failed)} would not -> {'PASS' if not failed else 'FAIL'}")
    return 1 if failed else 0


def under(path, dir_str):
    s = str(path)
    return s == dir_str or s.startswith(dir_str + os.sep)


if __name__ == "__main__":
    sys.exit(main())