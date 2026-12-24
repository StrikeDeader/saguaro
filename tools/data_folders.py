"""tools/data_folders.py - the data folder beside the project (where the downloads go by default): the first of
`saguaro-data` / `Saguaro-data` / `Maya-data` that exists beside the project folder, else `saguaro-data` (a new
install creates it).  One rule, one place: saguaro.py (`default_models_dir`, and `models_folder` for the setup),
serve/models.py (the Models page) and tools/qwen4_dayone.py all read the data folder through here - no second copy
of the order.  An existing folder is never renamed, moved, symlinked or removed: when two exist the first in the
order is used and the setup says which one it is (and that the others are not, left as they are).  A config's
explicit `models_dir` (or `--models-dir`) always wins and is never rewritten - it is not read here."""
from __future__ import annotations

import os
from pathlib import Path

FOLDERS = ("saguaro-data", "Saguaro-data", "Maya-data")   # the resolution order: the first that exists is used.
                                                          # `saguaro-data` is the new install's; `Saguaro-data`
                                                          # (the 11-22 rebrand) and `Maya-data` (upstream Maya's)
                                                          # are earlier setups', kept working as they are.


def _present(parent: Path) -> list:
    """The FOLDERS names that are folders in `parent`, in resolution order, by the names the disk lists: on a
    case-insensitive disk (macOS, Windows) is_dir() answers for `saguaro-data` and `Saguaro-data` alike, and one
    folder counted as two.  A parent that cannot be listed falls back to asking for each name."""
    try:
        names = set(os.listdir(parent))
    except OSError:
        names = set(FOLDERS)
    return [name for name in FOLDERS if name in names and (parent / name).is_dir()]


def data_dir(root: Path) -> Path:
    """The data folder beside `root` (the project folder): the first of FOLDERS that exists there, else FOLDERS[0]
    (`saguaro-data`, which a new install creates).  An existing folder is never renamed, moved or removed."""
    parent = Path(root).resolve().parent
    return parent / (_present(parent) or FOLDERS)[0]


def models_dir(root: Path) -> Path:
    """The models folder: `<the data folder>/models` (data_dir)."""
    return data_dir(root) / "models"


def existing(root: Path) -> list:
    """The data folders that exist beside `root`, in resolution order (empty on a fresh install).  Two or more: the
    first is used and the setup says which one it is - the others are not used, left as they are."""
    parent = Path(root).resolve().parent
    return [parent / name for name in _present(parent)]