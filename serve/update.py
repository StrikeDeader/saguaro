"""The dashboard's About > Updates: is a newer Saguaro release out, and updating this folder to it.

The check asks GitHub for the latest release of the repository this folder was cloned from (git's origin; else
ksanislo/saguaro) - only when the dashboard asks, at most every six hours (SAGUARO_UPDATE_CHECK=0 turns it off).
A repository without a single release answers 404: that is no error, just "no releases have been published yet".
A folder on a branch (a beta / development channel - the owner's rule, 12-04: handled exactly like a release, only
the ref differs) asks origin for that branch's tip instead, and updates within the branch; a folder at a release
tag says "release", a detached one "commit" (channel()).  Updating fast-forwards the git checkout to the release's
tag (or the branch's tip), then the server ends with UPDATE_EXIT: saguaro.sh /
START-SAGUARO.bat (saguaro.py) start Saguaro again, which compiles what changed in the engine and loads the model.  A folder
that can't do that (no git, local changes, a server started some other way) gets the reason and the steps by hand.

engine_stale_note() is the U1 half: when a git pull moved the source past the engine's build stamp, the one line
that says so and names the command (./saguaro.sh --update) - the server prints it under a supervisor, and the
dashboard's About shows it."""
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from saguaro_version import RELEASE_TAG, saguaro_version  # the version text the banner uses: a clone names its git
#  commit; the release-tag shape both this and saguaro.py's --update compare by (L9: one place, so neither drifts)

ROOT = Path(__file__).resolve().parents[1]
REPO = "ksanislo/saguaro"
UPDATE_EXIT = 75                    # the server's exit code that tells saguaro.py: updated, start again (EX_TEMPFAIL)
RESTART_EXIT = 76                   # ... the dashboard saved a new port: start again with the saved config
SUPERVISED = "SAGUARO_RESTART_ON_UPDATE"   # set by saguaro.py for the server it starts: it starts it again after an update
CHECK_EVERY = 6 * 3600
RETRY_AFTER = 10 * 60               # GitHub not reached: ask again after this
BRANCH_WAIT = 8                     # a beta check waits this long for its git fetch (the release path's urlopen cap)


def vtuple(v):
    m = RELEASE_TAG.match(str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def channel(root: Path = ROOT) -> dict:
    """Which channel this checkout is on (the owner's rule, 12-04: a beta / development / prerelease branch is
    handled exactly like a release - same setup, same update, same configs; only the channel says where this folder
    sits, and updates stay within it):
      {"channel": "release", "ref": tag, "version": ...}  HEAD is exactly a release tag;
      {"channel": "beta", "branch": ..., "ref": branch}    this folder tracks a branch;
      {"channel": "commit", "ref": ...}                    detached at a commit that is no tag's;
      {"channel": None}                                    a folder without git."""
    root = Path(root)
    if not (root / ".git").exists():
        return {"channel": None}
    try:
        r = git(root, "describe", "--tags", "--exact-match", "HEAD", timeout=20)
        if r.returncode == 0:
            tag = r.stdout.strip()
            if vtuple(tag):
                return {"channel": "release", "ref": tag, "version": tag.lstrip("v")}
        r = git(root, "symbolic-ref", "--short", "HEAD", timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            b = r.stdout.strip()
            return {"channel": "beta", "branch": b, "ref": b}
        r = git(root, "rev-parse", "--short", "HEAD", timeout=20)
        return {"channel": "commit", "ref": r.stdout.strip() if r.returncode == 0 else None}
    except (OSError, subprocess.SubprocessError):
        return {"channel": None}


def engine_stale_note(root: Path = ROOT, cfg: dict | None = None) -> str | None:
    """The config's engine compiled from a source this folder does not have any more (a git pull since the build:
    the build's stamp differs from the folder's source hash), in one line naming the command that fixes it - or None
    when the build matches the source, or there is nothing to compare (no config, no engine, no stamp: a start that
    compiles its own engine says more than this can).  serve/server.py prints it when a supervisor started it (a
    supervised start must not compile: it would time out the supervisor's health check) and the dashboard's About
    shows it."""
    exe = str((cfg or {}).get("exe") or "")
    if not exe:
        return None
    root = Path(root)
    backend = str((cfg or {}).get("backend") or "cuda")
    build = root / {"hip": "build-hip", "metal": "build-metal", "intel": "build-sycl"}.get(backend, "build")
    try:
        stamp = json.loads((build / "MAYA-BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None                       # (nothing was ever built here: the start compiles, or fails on its own)
    try:
        import setup as S                 # (the one source-hash function - setup.py runs nothing on import)
        src = S.source_hash(S.ENGINE_SOURCES)
    except Exception:
        return None
    if not src or stamp.get("src") == src:
        return None
    me = "START-SAGUARO.bat" if os.name == "nt" else "./saguaro.sh"
    return (f"the engine was compiled from a source this folder does not have any more (the build's stamp says "
            f"{stamp.get('src')}, the folder is at {src}): run {me} --update, then restart this server")


def git(root, *args, timeout=60):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


def last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no output"


def origin_repo(root=ROOT) -> str:
    """owner/name of the GitHub repository this folder was cloned from (a fork checks its own releases)."""
    try:
        r = git(root, "remote", "get-url", "origin", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return REPO
    m = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", r.stdout.strip())
    return m.group(1) if r.returncode == 0 and m else REPO


def summary(notes: str) -> str:
    """A release's first sentence (the notes open with one bold summary sentence)."""
    for ln in (notes or "").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            return re.sub(r"[*_`]", "", ln)[:300]
    return ""


class Updater:
    def __init__(self, current: str | None, root: Path = ROOT):
        self.current = current
        self.root = Path(root)
        self.label = saguaro_version(current or "?", self.root)   # what the page calls this version, as the banner does
        self.lock = threading.Lock()       # one check or one update at a time
        self.latest = None                 # {"version", "url", "summary", "published"}
        self.checked = 0.0
        self.next_check = 0.0
        self.error = None
        self.no_releases = False           # the repository answers 404: no release has been published yet
        self.state = None                  # {"state": "updating" | "failed", "to", "started", "error"}
        self.thread = None
        self.fetcher = None                # a beta check's git fetch (its own thread: a slow origin holds no request)
        self.held = {}                     # tag -> this checkout already holds that release (asked of git once)
        try:
            self.channel = channel(root)   # release / beta <branch> / commit: the About says it, and a beta
        except Exception:                  #  updates stay within its branch (the owner's rule, 12-04)
            self.channel = {"channel": None}

    # ---------------------------------------------------------------- is there a newer release
    def enabled(self) -> bool:
        return os.environ.get("SAGUARO_UPDATE_CHECK", "1") != "0"

    def check(self, force: bool = False) -> dict:
        if self.enabled() and (force or time.time() >= self.next_check):
            if (self.channel or {}).get("channel") == "beta":
                self._check_branch(force)
                return self.info()
            with self.lock:
                if force or time.time() >= self.next_check:
                    self._fetch_latest()
        return self.info()

    def _check_branch(self, force: bool):
        """A beta check's git fetch (up to 600 s) runs on its own thread, outside self.lock: the request waits at most
        BRANCH_WAIT and answers with what is known, the fetch fills it in when done (one at a time)."""
        with self.lock:
            t = self.fetcher
            if (t is None or not t.is_alive()) and (force or time.time() >= self.next_check):
                t = self.fetcher = threading.Thread(target=self._fetch_latest, daemon=True)
                t.start()
        if t is not None:
            t.join(BRANCH_WAIT)

    def _fetch_latest(self):
        repo = origin_repo(self.root) if (self.root / ".git").exists() else REPO
        if (self.channel or {}).get("channel") == "beta":
            self._fetch_branch(repo)       # (a beta / development branch: the newest code is the branch's tip)
            return
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest",
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": f"saguaro/{self.current or '?'}"})
        self.no_releases = False
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                rel = json.loads(r.read().decode("utf-8"))
            tag = str(rel.get("tag_name") or "")
            if not vtuple(tag):
                raise ValueError(f"the latest release's tag is not a version ({tag[:40]!r})")
            self.latest = {"version": tag.lstrip("v"), "tag": tag, "url": rel.get("html_url"),
                           "summary": summary(rel.get("body") or ""), "published": rel.get("published_at"),
                           "repo": repo}
            self.error = None
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except urllib.error.HTTPError as e:
            if e.code == 404:                           # GitHub was reached; the repository has no releases yet
                self.latest = None                      # a normal state: no error, no retry storm, the usual six hours
                self.error = None
                self.no_releases = True
                self.checked = time.time()
                self.next_check = self.checked + CHECK_EVERY
                return
            self.error = f"GitHub could not be reached ({getattr(e, 'reason', None) or e})"
            self.next_check = time.time() + RETRY_AFTER
        except (OSError, ValueError) as e:              # offline, GitHub's rate limit, a proxy: say so, ask later
            self.error = f"GitHub could not be reached ({getattr(e, 'reason', None) or e})"
            self.next_check = time.time() + RETRY_AFTER

    def _fetch_branch(self, repo: str):
        """A beta / development channel: the newest code is the branch's tip on origin - the same update the release
        path does, only the ref differs (the owner's rule, 12-04).  The version shown is the branch's own VERSION
        line (a prerelease says so, e.g. 1.2.17-rc1 / -dev), else the commit."""
        b = self.channel.get("branch")
        try:
            r = git(self.root, "fetch", "origin", b, timeout=600)
            if r.returncode:
                raise RuntimeError(f"git fetch failed: {last_line(r.stderr)}")
            tip = git(self.root, "rev-parse", "FETCH_HEAD", timeout=20).stdout.strip()
            head = git(self.root, "rev-parse", "HEAD", timeout=20).stdout.strip()
            # (only when this folder is strictly behind the branch's tip: a commit of its own, or a divergence,
            #  is not an update - the by-hand line says so)
            behind = bool(tip) and tip != head and \
                git(self.root, "merge-base", "--is-ancestor", head, tip, timeout=20).returncode == 0
            if not behind:
                self.latest = None
                self.error = None
                self.checked = time.time()
                self.next_check = self.checked + CHECK_EVERY
                return
            ver = git(self.root, "show", "FETCH_HEAD:VERSION", timeout=20).stdout.strip()
            subj = git(self.root, "log", "-1", "--format=%s", "FETCH_HEAD", timeout=20).stdout.strip()
            self.latest = {"version": ver or tip[:9], "tag": tip[:9], "summary": subj[:300], "published": None,
                           "url": f"https://github.com/{repo}/commit/{tip}" if repo else None,
                           "repo": repo, "branch": b}
            self.error = None
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except (OSError, subprocess.SubprocessError, RuntimeError) as e:
            self.error = f"origin could not be reached ({e})"
            self.next_check = time.time() + RETRY_AFTER

    def holds(self, tag: str) -> bool:
        """This checkout is already at the release `tag` or past it (the tag's commit is in HEAD's history).  A release
        whose VERSION file was left at the one before (v1.1.86's) would else be offered again after every update, each
        one a model reload.  No git, no such tag here yet, a shallow clone without it: False, and VERSION decides."""
        if tag not in self.held:
            try:
                ok = ((self.root / ".git").exists() and bool(vtuple(tag))
                      and git(self.root, "merge-base", "--is-ancestor", f"refs/tags/{tag}", "HEAD",
                              timeout=20).returncode == 0)
            except (OSError, subprocess.SubprocessError):
                ok = False
            self.held[tag] = ok
        return self.held[tag]

    def newer(self) -> bool:
        if (self.channel or {}).get("channel") == "beta":
            return bool(self.latest)       # (the branch's tip is ahead of HEAD: _fetch_branch said so)
        cur, new = vtuple(self.current), vtuple(self.latest and self.latest["version"])
        return bool(cur and new and new > cur) and not self.holds(self.latest.get("tag") or "")

    # ---------------------------------------------------------------- can this folder update itself
    def blocker(self) -> str | None:
        """Why this install can't update itself from the page (None: it can)."""
        if not os.environ.get(SUPERVISED):
            return "this server was not started by ./setup.sh or START-SAGUARO.bat, which start it again after an update"
        if not (self.root / ".git").exists():
            return "this folder is not a git checkout (it was downloaded as an archive)"
        try:
            r = git(self.root, "status", "--porcelain", "--untracked-files=no", timeout=20)
        except (OSError, subprocess.SubprocessError):
            return "git is not installed"
        if r.returncode != 0:
            return f"git can't read this folder ({last_line(r.stderr)})"
        if r.stdout.strip():
            return "files in this folder were changed by hand (git status lists them)"
        return None

    def info(self) -> dict:
        newer = self.newer()
        why = self.blocker() if newer else None
        state = dict(self.state) if self.state else None
        return {"current": self.current, "current_label": self.label, "enabled": self.enabled(),
                "latest": self.latest, "newer": newer, "channel": self.channel,
                "checked": self.checked or None, "error": self.error, "no_releases": self.no_releases,
                "can_update": newer and why is None,
                "blocker": why, "state": state,
                "by_hand": ("git pull, then start Saguaro again (./setup.sh or START-SAGUARO.bat)" if (self.root / ".git").exists()
                            else "download the new release from GitHub into a new folder")}

    def busy(self) -> bool:
        return bool(self.state) and self.state.get("state") == "updating"

    # ---------------------------------------------------------------- the update itself
    def start(self, svc) -> dict:
        """Update to the latest release on a thread (after the request in flight; new requests get a 503 meanwhile)."""
        with self.lock:                                 # two clicks: one update
            if not self.newer():
                raise ValueError("this is the latest version")
            why = self.blocker()
            if why:
                raise ValueError(f"Saguaro can't update itself here: {why}")
            if self.busy():
                raise ValueError("an update is already running")
            if getattr(svc, "config_path", None):       # (else this server would end into a start that refuses)
                from serve import driver                # (lazy: serve/driver imports this module)
                driver.settings_gate(svc, svc.config_path)
            self.state = {"state": "updating", "to": self.latest["version"], "started": time.time(), "error": None}
            self.thread = threading.Thread(target=self._update, args=(svc, self.latest["tag"]), daemon=True)
            self.thread.start()
            return dict(self.state)

    def _update(self, svc, tag: str):
        with svc.fifo:                                  # the request in flight finishes first
            print(f"[saguaro] updating Saguaro to {tag} ...", flush=True)
            beta = (self.channel or {}).get("channel") == "beta"
            before = None
            try:
                before = git(self.root, "rev-parse", "HEAD", timeout=20).stdout.strip()
                if beta:                                # (a beta / development branch: fast-forward to its tip)
                    r = git(self.root, "fetch", "origin", self.channel["branch"], timeout=600)
                    if r.returncode:
                        raise RuntimeError(f"git fetch failed: {last_line(r.stderr)}")
                    if git(self.root, "merge-base", "--is-ancestor", "HEAD", "FETCH_HEAD",
                           timeout=20).returncode != 0:
                        raise RuntimeError("this folder has commits the branch does not have (git pull, or set "
                                           "them aside, then update again)")
                    r = git(self.root, "merge", "--ff-only", "FETCH_HEAD", timeout=120)
                    if r.returncode:
                        raise RuntimeError(f"this folder can't move straight to the branch's tip "
                                           f"({last_line(r.stderr)}); update it by hand: git pull")
                else:
                    r = git(self.root, "fetch", "--tags", "origin", timeout=600)
                    if r.returncode:
                        raise RuntimeError(f"git fetch failed: {last_line(r.stderr)}")
                    r = git(self.root, "merge", "--ff-only", f"refs/tags/{tag}", timeout=120)
                    if r.returncode:
                        raise RuntimeError(f"this folder can't move straight to {tag} ({last_line(r.stderr)}); "
                                           "update it by hand: git pull")
            except (OSError, subprocess.SubprocessError, RuntimeError) as e:
                err = str(e)
                print(f"[saguaro] the update did not happen: {err}", flush=True)
                self.state.update(state="failed", error=err, ended=time.time())
                return
            print(f"[saguaro] updated the files {before[:9] if before else ''} -> {tag}; Saguaro starts again (saguaro.py "
                  "compiles what changed in the engine, then loads the model) ...", flush=True)
            svc.close_for_restart()
            os._exit(UPDATE_EXIT)
