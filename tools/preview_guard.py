"""tools/preview_guard.py - what keeps `--setup --preview` from changing anything outside its own folder.

Guard: one Python audit hook under every way to change a file (open for writing, mkdir, remove, rename, links, times,
rights, child processes; pathlib, os and shutil all pass it).  Outside the preview's folder it refuses, names the path
and keeps it in `refused`.  Reading stays free.

Mirror: a real model folder as the setup sees it in a preview: real folders inside the preview's own, each file a
symbolic link to the real one.  What the setup writes, renames or deletes there is the preview's; a link opened for
writing is dropped first, so the write never reaches the file behind it.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

MAC = sys.platform == "darwin"                 # (read here: a pretend Mac patches sys.platform)
WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# event -> which of its arguments are paths a call changes: (the path, its dir_fd or None); links are followed for the
# events in FOLLOWS only (a link is removed or renamed itself)
CHANGES = {"open": ((0, None),), "os.mkdir": ((0, 2),), "os.remove": ((0, 1),), "os.rmdir": ((0, 1),),
           "os.rename": ((0, 2), (1, 3)), "os.link": ((0, 2), (1, 3)), "os.symlink": ((1, 2),),
           "os.truncate": ((0, None),), "os.chmod": ((0, 2),), "os.chown": ((0, 3),), "os.utime": ((0, 3),),
           "os.chflags": ((0, None),), "os.setxattr": ((0, None),), "os.removexattr": ((0, None),),
           "shutil.rmtree": ((0, 1),), "sqlite3.connect": ((0, None),)}
FOLLOWS = {"open", "os.truncate", "os.chmod", "os.chown", "os.utime", "os.chflags", "os.setxattr", "os.removexattr",
           "sqlite3.connect"}
CHILDREN = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile", "pty.spawn"}
READERS = {"nvidia-smi", "rocminfo", "lsmod", "ldconfig", "uname"}     # (programs that only report)
FILES_MAX = 50000                              # (a folder this full is no model folder)

_active = None                                 # the one Guard in force (an audit hook cannot be taken out again)
_hooked = False
_reading = threading.local()


class Refused(PermissionError):
    """A change outside the preview's folder that did not happen."""


def _hook(event: str, args: tuple) -> None:
    g = _active
    if g is not None and (event in CHANGES or event in CHILDREN):
        g.check(event, args)


def _in_folder(fd) -> str | None:
    """The folder an open dir_fd stands for."""
    if MAC:
        import fcntl
        return fcntl.fcntl(fd, 50, bytes(1024)).split(b"\0", 1)[0].decode()     # (F_GETPATH)
    return os.readlink(f"/proc/self/fd/{fd}")


class Guard:
    def __init__(self, root: Path):
        self.root = os.path.realpath(root)
        self.refused: list[str] = []

    def __enter__(self):
        global _active, _hooked
        if _active is not None:
            raise RuntimeError("a preview is running already")
        if not _hooked:
            sys.addaudithook(_hook)
            _hooked = True
        self._old = [(o, n, getattr(o, n)) for o, n in ((os, "link"), (os, "mkfifo"), (os, "mknod"),
                                                        (shutil, "copyfile"), (shutil, "copy2")) if hasattr(o, n)]
        old = {n: f for _o, n, f in self._old}

        def checked(name):                     # (no audit event of their own)
            def fn(path, *a, **kw):
                self.path(f"os.{name}", path, False)
                return old[name](path, *a, **kw)
            return fn

        for n in ("mkfifo", "mknod"):
            if n in old:
                setattr(os, n, checked(n))
        # a hard link would share the real file, a copy of model files would fill the disk: a symbolic link for both
        if "link" in old:
            os.link = lambda src, dst, **kw: old["link"](src, dst, **kw) if kw else os.symlink(os.path.abspath(src), dst)

        def copy(name):
            def fn(src, dst, *a, **kw):
                to = os.path.join(dst, os.path.basename(src)) if os.path.isdir(dst) else os.fspath(dst)
                self.path(f"shutil.{name}", to, False)
                if os.path.getsize(src) < 64 << 20:
                    return old[name](src, dst, *a, **kw)
                if os.path.lexists(to):
                    os.unlink(to)
                os.symlink(os.path.abspath(src), to)
                return dst
            return fn

        shutil.copyfile, shutil.copy2 = copy("copyfile"), copy("copy2")
        self._bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        _active = self
        return self

    def __exit__(self, *exc):
        global _active
        _active = None
        sys.dont_write_bytecode = self._bytecode
        for o, n, f in self._old:
            setattr(o, n, f)

    def inside(self, path: str) -> bool:
        return path == self.root or path.startswith(self.root + os.sep)

    def refuse(self, what: str, path: str):
        self.refused.append(f"{what}: {path}")
        raise Refused(1, f"refused in a preview ({what})", path)

    def path(self, event: str, path, follow: bool, dir_fd=None) -> None:
        p = os.fsdecode(path)
        if isinstance(dir_fd, int) and dir_fd >= 0 and not os.path.isabs(p):
            p = os.path.join(_in_folder(dir_fd), p)
        p = os.path.abspath(p)
        real = os.path.realpath(p) if follow else os.path.join(os.path.realpath(os.path.dirname(p)), os.path.basename(p))
        if not self.inside(real):
            self.refuse(event, real)

    def check(self, event: str, args: tuple) -> None:
        if event in CHILDREN:
            return self.child(event, args)
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int) or not (flags or 0) & WRITES and not set(mode or "") & set("wax+"):
                return
            try:
                if stat.S_ISCHR(os.stat(path).st_mode):                 # (the terminal, /dev/null)
                    return
            except OSError:
                if os.name == "nt" and os.fsdecode(path).upper() in ("NUL", "CON", "CONIN$", "CONOUT$"):
                    return
            self.own_copy(os.path.abspath(os.fsdecode(path)), flags or 0)
        if event == "sqlite3.connect" and args[0] in (":memory:", b":memory:", ""):
            return
        for i, fd in CHANGES[event]:
            if isinstance(args[i], int):                               # (an open file: it passed when it was opened)
                continue
            if event == "os.mkdir" and os.path.isdir(args[i]):         # (there already: nothing would change)
                continue
            self.path(event, args[i], event in FOLLOWS, args[fd] if fd is not None and len(args) > fd else None)

    def own_copy(self, p: str, flags: int) -> None:
        """A mirrored file about to be written: the link goes, so the preview's own file takes its place."""
        here = os.path.join(os.path.realpath(os.path.dirname(p)), os.path.basename(p))
        if not self.inside(here) or not os.path.islink(here) or self.inside(os.path.realpath(here)):
            return
        real = os.path.realpath(here)
        if not flags & os.O_TRUNC and os.path.isfile(real):
            if os.path.getsize(real) > 64 << 20:                       # (written in part: not worth a copy)
                self.refuse("open", real)
            with open(real, "rb") as f:
                data = f.read()
            os.unlink(here)
            with open(here, "wb") as f:
                f.write(data)
            return
        os.unlink(here)

    def child(self, event: str, args: tuple) -> None:
        if getattr(_reading, "on", False):
            return
        cmd = args[1] if event == "subprocess.Popen" else args[1] if event == "os.posix_spawn" else args[0]
        cmd = [cmd] if isinstance(cmd, (str, bytes)) else list(cmd or [])
        name = os.path.basename(os.fsdecode(cmd[0])) if cmd else "?"
        if event != "os.system" and name.removesuffix(".exe") in READERS:
            return
        if event != "os.system" and name == "sysctl" and len(cmd) == 3 and os.fsdecode(cmd[1]) == "-n" and \
                "=" not in os.fsdecode(cmd[2]):                                        # (macOS: one value, read)
            return
        if cmd and os.path.isabs(cmd[0]) and self.inside(os.path.realpath(cmd[0])):    # (the preview's own empty stand-in)
            return
        self.refuse("run", " ".join(os.fsdecode(c) for c in cmd[:6]))


def reader(fn):
    """fn runs programs only to read what they say (setup.out: `--version`, sysctl, lsblk ...)."""
    def run(*a, **kw):
        was, _reading.on = getattr(_reading, "on", False), True
        try:
            return fn(*a, **kw)
        finally:
            _reading.on = was
    return run


class Mirror:
    def __init__(self, root: Path, install: Path):
        self.root = Path(os.path.realpath(root))
        self.disk = self.root / "disk"         # disk/<the real absolute path>
        self.state = Path(install) / "var" / "models"
        self.pairs: dict[str, str] = {str(self.state): str(self.root / "var" / "models")}
        self.links = self._can_link()

    def _can_link(self) -> bool:
        probe = self.root / "link-probe"
        try:
            os.symlink(self.root, probe)
            probe.unlink()
            return True
        except OSError:                        # (Windows without the right to make links: real paths, the guard alone)
            return False

    def _at(self, p: str) -> str:
        drive, rest = os.path.splitdrive(p)
        return os.path.join(str(self.disk), drive.strip(":\\/").replace("\\", "_"), rest.lstrip("\\/")) if drive else \
            str(self.disk) + p

    def folder(self, path) -> Path:
        """The mirror of a real model folder (a file: of the folder it is in), its Engram neighbours with it."""
        p = os.path.abspath(os.path.expanduser(path))
        if not self.links or p == str(self.root) or p.startswith(str(self.root) + os.sep):
            return Path(path)
        for real, mine in sorted(self.pairs.items(), key=lambda x: -len(x[0])):
            if p == real or p.startswith(real + os.sep):
                return Path(mine + p[len(real):])
        if os.path.isfile(p):
            return self.folder(os.path.dirname(p)) / os.path.basename(p)
        mine = self._at(p)
        self.link(p, mine)
        self.pairs[p] = mine
        up = os.path.dirname(p)
        for name in sorted(os.listdir(up)) if os.path.isdir(up) and up != p else ():
            if name.startswith(("Engram", "dspark")) and os.path.isdir(os.path.join(up, name)):   # (shared by the
                self.folder(os.path.join(up, name))                                               #  quants beside them)
        return Path(mine)

    def link(self, real: str, mine: str, skip: tuple = ()) -> None:
        os.makedirs(mine, exist_ok=True)
        seen, n, todo = set(), 0, [(real, mine)]
        while todo:
            src, dst = todo.pop()
            key = os.path.realpath(src)
            if key in seen or not os.path.isdir(src) or key == str(self.root):
                continue
            seen.add(key)
            os.makedirs(dst, exist_ok=True)
            try:
                names = sorted(os.listdir(src))
            except OSError:
                continue
            for name in names:
                s, d = os.path.join(src, name), os.path.join(dst, name)
                if os.path.isdir(s):
                    if name in skip:
                        os.makedirs(d, exist_ok=True)
                    elif name != ".git":
                        todo.append((s, d))
                elif not os.path.lexists(d):
                    n += 1
                    if n > FILES_MAX:
                        raise SystemExit(f"  [X]  {real}: more than {FILES_MAX} files - name the model's own folder")
                    os.symlink(s, d)

    def config(self, cfg):
        """A config as the setup may use it in a preview: the paths into model folders and kept state, mirrored."""
        inst = cfg.get("installer") if isinstance(cfg, dict) else None
        if not isinstance(inst, dict):
            return cfg
        cfg = json.loads(json.dumps(cfg))
        for key in ("models_dir", "files_dir", "model_dir", "gguf_dir", "gguf"):
            if inst.get(key) and os.path.exists(os.path.expanduser(inst[key])):
                cfg["installer"][key] = str(self.folder(inst[key]))
        if inst.get("data_dir") and os.path.isdir(inst["data_dir"]):
            cfg["installer"]["models_dir"] = inst.get("models_dir") and cfg["installer"]["models_dir"] or \
                str(self.folder(os.path.join(inst["data_dir"], "models")))

        def mirrored(v):
            if isinstance(v, dict):
                return {k: mirrored(x) for k, x in v.items()}
            if isinstance(v, list):
                return [mirrored(x) for x in v]
            if isinstance(v, str) and os.path.isabs(v):
                for real, mine in sorted(self.pairs.items(), key=lambda x: -len(x[0])):
                    if v == real or v.startswith(real + os.sep):
                        return mine + v[len(real):]
            return v
        return mirrored(cfg)

    def real(self, path) -> str:
        """The real path a mirrored one stands for."""
        return self.shown(os.path.abspath(path))

    def shown(self, text):
        """What the setup says, with the real paths."""
        if not isinstance(text, str) or str(self.root) not in text and json.dumps(str(self.root))[1:-1] not in text:
            return text
        for real, mine in sorted(self.pairs.items(), key=lambda x: -len(x[1])):
            for form in (str, lambda s: json.dumps(s)[1:-1]):
                text = text.replace(form(mine), form(real))
        return text if os.name == "nt" else text.replace(str(self.disk), "")
