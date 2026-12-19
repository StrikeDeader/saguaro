"""serve/savings.py - what the tokens Saguaro served would have cost on the model's own API: the web app's "Saved" line.

Every finished request adds its tokens to the running model's count: the prompt it read new, the prompt it reused from
its own cache (an API bills that as cached input, far cheaper) and what it wrote.  The count is kept per model + quant
in the install's ONE state file, var/state/token-savings.json (state_path), shared by every config of the install, so
it adds up across starts, config renames and folders; at a start migrate() folds the ledgers of the older locations
(beside the running config, configs/, the install root) into it and keeps each as *.migrated.  "this start" is the
server's own.

The prices are the model's own API's (the developer's, not a reseller's), per 1M tokens: one source,
data/api-prices.json, refilled from OpenRouter's public model list at each release (tools/refresh_prices.py rewrites
the file; the built-in table of this module is that same file read at import), so nothing needs a hand-maintained
price list and no release has two copies to keep in step.
DeepSeek charges twice its off-peak price at its peak hours (Monday to Friday, 01:00-04:00 and 06:00-10:00 UTC; its
Chinese public holidays are off-peak too, which this does not know - those days count as peak), so a request finished
then is counted at that price.  A model without a known API price is counted in tokens only.  Electricity is not
counted.

The page's Settings > Savings can change a model's prices (or give one to a model without them): they are kept in the
same file ("prices", by model name) and every total is counted again with them - the file keeps tokens, not dollars.

The default prices come from data/api-prices.json in this folder: {"as_of": "YYYY-MM", "prices": {model name: an entry}}
- the same entries the built-in table is made of: it IS this file, read at import (below).  A file that cannot be read
or does not check out (check_price) is ignored with one log line, and the built-ins are used; a model the file does not
name keeps its built-in entry; a file that cannot be read at import leaves the built-ins empty, with one log line.

With live_prices on (Settings > Savings, the run config's "live_prices", or SAGUARO_LIVE_PRICES=1 - off by default,
nothing leaves the box unless the user turns it on), the server fetches OpenRouter's public model list at most once a
day, and at a start whose cache is older (openrouter.ai/api/v1/models, no key, no user data; a background thread, a
10 s timeout; the result cached with its fetch time beside the count file).  On any failure the cache or the shipped
table counts, with one log line.  The precedence: the page's own prices > the fetched OpenRouter prices >
data/api-prices.json > the built-ins (that same file as read at import); the Savings line says which of them counts.
The switch's choice is kept where the next start finds it: the run config ("live_prices") when this server owns its
configs, and - under a supervisor (llama-swap), which owns them - this ledger file's own top-level "live_prices",
read back at the start.  The start's answer, then: SAGUARO_LIVE_PRICES > the run config's "live_prices" > the choice
saved in the ledger file (live_enabled, saved_live)."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

FILE = "token-savings.json"
ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = ("var", "state")        # the install's own state folder - the one install_state keeps var/ under (its
                                    # models' sessions and expert profiles): per install, so a second install
                                    # (production and its beta) keeps its own, as var/models/ does


def state_path(root=None) -> Path:
    """The install's ONE savings ledger: <install>/var/state/token-savings.json, shared by every config of the
    install - the count is the model's, not the config file's (a model set up twice, under two config names and in
    two folders, keeps one total).  migrate() folds the ledgers of the older locations into it at the start."""
    return (ROOT if root is None else Path(root)).joinpath(*STATE_DIR, FILE)


def ledger_path(config: Path | None = None, env=None) -> Path | None:
    """Where the count is kept: the install's one state file (var/state/token-savings.json - state_path), or
    SAGUARO_SAVINGS_PATH (a file; its folder must be writable, the temporary file is written next to it).  "off"
    (or "none", "0") keeps no file: the count lives only until the stop.  `config` is kept for callers' sake; the
    state file does not depend on where the config sits - migrate() reads the old beside-the-config ledgers."""
    v = ((os.environ if env is None else env).get("SAGUARO_SAVINGS_PATH") or "").strip()
    if v.lower() in ("off", "none", "0"):
        return None
    return Path(v).expanduser() if v else state_path()


def entry_model(key: str, e: dict) -> str | None:
    """The model an entry is priced by: its own "model", else its key's model part (ledgers folded by 1.3.3's migrate()
    lost the field on every entry but the running one's)."""
    return e.get("model") or (str(key).split("|", 1)[0] or None)


def entry_key(model, quant=None) -> str:
    """A ledger entry's key: the model + quant it counts ("deepseek-v4.1-flash|UD-Q8_K_XL", the model alone when it
    has no quant) - not a config's file name, so a model keeps one entry across renames, folders and installs'
    configs.  quant_label's figures carry no "|" of their own."""
    m = str(model or "").strip()
    q = str(quant or "").strip()
    return f"{m}|{q}" if q else m
BANDS = ("base", "peak")
REFERENCES: list = []                       # (filled below by builtin_table: check_price/reference may run first)
PRICES_AS_OF = ""
# The built-in price table (REFERENCES and PRICES_AS_OF, loaded just below parse_price_file): one source - the entries
# are data/api-prices.json read at import, the file tools/refresh_prices.py refills from OpenRouter's public model
# list at each release (docs/RELEASE-CHECKS.md), so no release writes figures into code and no second copy drifts.
# Per 1M tokens, in US dollars; "match": the regex of model names an entry fits; "peak": the factor at that API's
# peak hours; "openrouter": the family's id in OpenRouter's public model list (the live fetch, tools/refresh_prices.py).


def reference(model: str | None) -> dict | None:
    for r in REFERENCES:
        if re.search(r["match"], str(model or ""), re.I):
            return {k: v for k, v in r.items() if k != "match"}
    return None


PRICE_KEYS = ("input", "cached", "output")


def check_price(model: str, p: dict) -> dict:
    """A price the page set for `model`: three numbers of dollars per 1M tokens, and the peak factor of an entry that
    has one (DeepSeek's peak hours) - checked."""
    if not isinstance(p, dict):
        raise ValueError("a price is input, cached and output, in dollars per 1M tokens")
    out = {}
    for k in PRICE_KEYS:
        v = p.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000:
            raise ValueError(f"{k}: a number of dollars per 1M tokens, from 0 to 1000")
        out[k] = float(v)
    base = reference(model)
    f = p.get("peak")
    if f is None:
        f = base.get("peak") if base else None         # (DeepSeek's peak hours: only where they are its own)
    if f is not None:                                  # (an entry that carries one keeps it: the live fetch builds
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not 1 <= f <= 10:   #  its entries by the api
            raise ValueError("peak hours: a factor from 1 to 10")                          #  name, which may not match)
        out["peak"] = float(f)
    if p.get("api") is not None:
        out["api"] = str(p["api"]).strip()[:40]
    if p.get("openrouter") is not None:                   # the family's id in OpenRouter's public model list
        out["openrouter"] = str(p["openrouter"]).strip()[:100]
    return out


PRICE_FILE = "api-prices.json"                                  # the shipped fallback, beside this folder's code
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"          # the public model list: no key, nothing about the user
LIVE_FILE = "openrouter-prices.json"                            # the cached fetch, beside the ledger's file
AS_OF = re.compile(r"^\d{4}-\d{2}$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def file_prices(prices: dict) -> dict:
    """A price file's "prices": every entry checked with check_price (plus its "match" regex, the model names it fits);
    raises ValueError on the first entry that is not a price."""
    out = {}
    for name, p in prices.items():
        v = check_price(str(name), p)
        pat = str(p.get("match")) if p.get("match") is not None else re.escape(str(name))
        try:
            re.compile(pat)
        except re.error:
            raise ValueError(f"{name}: its match is not a regex")
        v["match"] = pat[:200]
        out[str(name)] = v
    return out


def parse_price_file(text: str) -> tuple:
    """The file's text as {"as_of", "prices"} - or why it cannot be used: (None, why)."""
    try:
        doc = json.loads(text)
    except ValueError as e:
        return None, f"not JSON ({e})"
    if not (isinstance(doc, dict) and isinstance(doc.get("as_of"), str) and AS_OF.match(doc["as_of"])
            and isinstance(doc.get("prices"), dict)):
        return None, "not an as_of month and a prices object"
    try:
        return {"as_of": doc["as_of"], "prices": file_prices(doc["prices"])}, None
    except (ValueError, TypeError) as e:
        return None, str(e)


def load_price_file(path: Path) -> dict | None:
    """data/api-prices.json (or a cached copy of it): the prices it holds, or None - a file that is missing is quiet,
    a file that is broken is ignored with one log line (the prices below it stay)."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        print(f"[saguaro] price file {path.name} ignored ({e}): the prices below it stay", flush=True)
        return None
    doc, why = parse_price_file(text)
    if doc is None:
        print(f"[saguaro] price file {path.name} ignored ({why}): the prices below it stay", flush=True)
    return doc


def builtin_table() -> tuple:
    """The built-in table, REFERENCES and PRICES_AS_OF: data/api-prices.json read at import - the file is the one
    source (tools/refresh_prices.py is its one writer: a release that refills the file refills these with it).  A
    file that is missing, unreadable or does not check out leaves the table empty with one log line: Saved counts
    tokens only until the file is fixed (a shipped file that does not check out is a release bug - serve's
    test_savings.py refuses to ship one)."""
    try:
        text = (ROOT / "data" / PRICE_FILE).read_text(encoding="utf-8")
    except OSError as e:
        print(f"[saguaro] no built-in prices: data/{PRICE_FILE} not readable ({e}): Saved counts tokens only",
              flush=True)
        return [], ""
    doc, why = parse_price_file(text)
    if doc is None:
        print(f"[saguaro] no built-in prices: data/{PRICE_FILE}: {why}: Saved counts tokens only", flush=True)
        return [], ""
    return list(doc["prices"].values()), doc["as_of"]


REFERENCES, PRICES_AS_OF = builtin_table()


def per_million(s) -> float:
    """One of OpenRouter's per-token USD strings ("0.000000075") as dollars per 1M tokens: exact, on the decimal
    string - never a float multiplied by a million.  ValueError: not a price."""
    try:
        return float(Decimal(str(s).strip()) * 1_000_000)
    except (InvalidOperation, AttributeError) as e:
        raise ValueError(f"not a per-token price ({str(s)[:20]!r})") from e


def price_families(disk: dict | None) -> dict:
    """The families a live fetch looks up, keyed by their OpenRouter id: the built-ins, overridden by the shipped
    file's entries (a release may add a family or retitle one there without touching the code)."""
    fam = {r["openrouter"]: {"name": r["api"], "api": r["api"], "match": r["match"],
                             **({"peak": r["peak"]} if r.get("peak") else {})}
           for r in REFERENCES if r.get("openrouter")}
    if disk:
        for name, p in disk["prices"].items():
            if p.get("openrouter"):
                fam[p["openrouter"]] = {"name": name, "api": p.get("api") or name, "match": p["match"],
                                        **({"peak": p["peak"]} if p.get("peak") else {})}
    return fam


def parse_openrouter(text: str, families: dict, now: float | None = None) -> tuple:
    """OpenRouter's model list as a price doc: every family whose id the list holds, its per-token strings (prompt,
    completion, input_cache_read) as dollars per 1M tokens - or (None, why this list cannot be used).  A family the
    list does not price simply keeps the price below it; only an answer that holds none of ours is refused."""
    try:
        listed = json.loads(text).get("data")
    except (ValueError, TypeError, AttributeError) as e:
        return None, f"not the model list ({e})"
    if not isinstance(listed, list):
        return None, "not the model list (no data array)"
    by_id = {}
    for m in listed:
        if isinstance(m, dict) and isinstance(m.get("id"), str):
            by_id.setdefault(m["id"].strip().lower(), m)
    found = {}
    for oid, f in families.items():
        entry = by_id.get(oid.lower())
        pr = entry.get("pricing") if isinstance(entry, dict) else None
        if not isinstance(pr, dict):
            continue                                        # (not listed: the prices below this family count)
        try:
            p = {"input": per_million(pr["prompt"]), "output": per_million(pr["completion"]),
                 "cached": per_million(pr["input_cache_read"])}
        except (KeyError, ValueError):
            continue                                        # (a free "-" or a malformed entry: same)
        if f.get("peak"):
            p["peak"] = f["peak"]                           # (peak hours are ours to know; the list shows the base)
        found[oid] = p
    if not found:
        return None, "none of our models in the list"
    prices = {}
    for oid, p in found.items():
        f = families[oid]
        prices[f["name"]] = file_prices({f["name"]: {**p, "api": f["api"], "match": f["match"], "openrouter": oid}}
                                        )[f["name"]]
    when = time.time() if now is None else now
    return {"as_of": time.strftime("%Y-%m-%d", time.gmtime(when)), "prices": prices}, None


def load_live_file(path: Path) -> dict | None:
    """The cached OpenRouter fetch (its prices and when they were fetched): a file that is missing is quiet, one that
    does not check out is ignored with one log line (the shipped table below it stays)."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        print(f"[saguaro] price cache {path.name} ignored ({e}): the shipped prices stay", flush=True)
        return None
    if not (isinstance(doc, dict) and isinstance(doc.get("prices"), dict)):
        print(f"[saguaro] price cache {path.name} ignored (not fetched prices): the shipped prices stay", flush=True)
        return None
    try:
        prices = file_prices(doc["prices"])
    except (ValueError, TypeError) as e:
        print(f"[saguaro] price cache {path.name} ignored ({e}): the shipped prices stay", flush=True)
        return None
    f = doc.get("fetched")
    fetched = float(f) if isinstance(f, (int, float)) and not isinstance(f, bool) else None
    as_of = str(doc.get("as_of") or "")
    if not DATE.match(as_of):
        as_of = time.strftime("%Y-%m-%d", time.gmtime(fetched if fetched is not None else time.time()))
    return {"as_of": as_of, "fetched": fetched, "prices": prices}


def env_live(env=None) -> bool | None:
    """What SAGUARO_LIVE_PRICES says about the live prices (1/on/true/yes or 0/off/false/no), or None when it says
    nothing: this beats the run config at the start, and the page's switch while the server runs."""
    v = ((os.environ if env is None else env).get("SAGUARO_LIVE_PRICES") or "").strip().lower()
    if v in ("1", "on", "true", "yes"):
        return True
    if v in ("0", "off", "false", "no"):
        return False
    return None


def saved_live(path) -> bool | None:
    """The live-prices choice a supervised start kept in the ledger file (its top-level "live_prices", beside the
    counts): True/False, or None when the file is missing, unreadable, or says nothing (a value that is not a bool) -
    the run config and the environment then answer as they always did.  serve/server.py reads it back at the start:
    SAGUARO_LIVE_PRICES > the run config's "live_prices" > this (live_enabled's saved)."""
    if path is None:
        return None
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    v = d.get("live_prices") if isinstance(d, dict) else None
    return bool(v) if isinstance(v, bool) else None


def live_enabled(cfg_value=None, env=None, saved=None) -> bool:
    """Whether the OpenRouter prices are wanted: SAGUARO_LIVE_PRICES (1/0) beats the run config's "live_prices",
    which beats the choice a supervised start saved in the ledger file (saved_live); all off by default - nothing
    leaves the box unless the user says so (docs/SETTINGS.md)."""
    v = env_live(env)
    if v is not None:
        return v
    if cfg_value is not None:
        return bool(cfg_value)
    return bool(saved)


def release_name() -> str:
    """What the Savings line calls this Saguaro (its built-in prices were prefilled from OpenRouter at it)."""
    try:
        from saguaro_version import installed_version
    except ImportError:
        return ""
    return installed_version(ROOT) or ""


class PriceBook:
    """The default prices one Ledger counts with: the page's own (Settings > Savings) beat these, and within these:
    the fetched OpenRouter prices (live_prices, off by default) > data/api-prices.json > the built-ins.
    The fetch runs on a background thread at most once a day, and at a start whose cache is older; it never makes a
    request or the start wait.  On any failure the cache or the shipped table counts, with one log line."""

    FETCH_EVERY = 24 * 3600                   # at most one fetch a day ...
    RETRY_AFTER = 3600                        # ... and after one that did not work, ask again after this
    TIMEOUT = 10                              # seconds: the list is never waited on for longer

    def __init__(self, folder: Path | None = None, repo_file: Path = ROOT / "data" / PRICE_FILE, live: bool = False):
        self.folder = Path(folder) if folder is not None else None
        self.repo_file = Path(repo_file)
        self.live_file = self.folder / LIVE_FILE if self.folder is not None else None    # the cache, by the ledger
        self.disk = load_price_file(self.repo_file)
        self.live = bool(live)
        self.live_doc: dict | None = None
        self.lock = threading.Lock()          # one fetch at a time; the network happens outside it
        self.next_try = 0.0
        self.error: str | None = None
        self.thread: threading.Thread | None = None
        if self.live:
            self.read_live_cache()            # (a default, off start touches nothing of the live cache at all)
        self.start()                          # (at start, when the cache is older; never blocks)

    def read_live_cache(self):
        """The cached fetch and when to ask again, read from beside the count: while the setting is on - at the
        start, and when the page turns it on - so a start with it off neither reads the file nor logs about it."""
        self.live_doc = load_live_file(self.live_file) if self.live_file is not None else None
        if self.live_file is not None:
            try:
                self.next_try = self.live_file.stat().st_mtime + self.FETCH_EVERY
            except OSError:
                pass

    def stale(self) -> bool:
        return time.time() >= self.next_try

    def families(self) -> dict:
        return price_families(self.disk)

    def start(self):
        """The prices are live and the cache is a day old: fetch on a background thread (the start, and every time
        the Savings page asks, call this; nothing here waits for the network)."""
        if not self.live or self.live_file is None or not self.stale():
            return
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return                        # (one fetch at a time)
            self.next_try = time.time() + self.RETRY_AFTER      # (a success moves it a day ahead)
            self.thread = t = threading.Thread(target=self._fetch, daemon=True)
        t.start()

    def refresh(self):
        """The Savings page asked: nothing to wait for - a fetch on its thread when the cache says it is time."""
        self.start()

    def set_live(self, on: bool):
        """Settings > Savings: on starts the daily fetch right away; off means the shipped table only - no network,
        and the cached fetch is ignored while off.  Turning it on reads the cache back (an on spell before this
        start counts again at once, and its age says whether a refetch is due)."""
        on = bool(on)
        if on and not self.live:
            self.read_live_cache()
        self.live = on
        self.start()

    def _fetch(self):
        why = None
        doc = None
        try:
            req = urllib.request.Request(OPENROUTER_URL, headers={"User-Agent": "saguaro/savings"})
            with urllib.request.urlopen(req, timeout=self.TIMEOUT) as r:
                text = r.read().decode("utf-8", "replace")
        except (OSError, ValueError) as e:                    # offline, a proxy, OpenRouter's limit: the shipped ones count
            why = str(getattr(e, "reason", None) or e)
        else:
            doc, why = parse_openrouter(text, self.families(), time.time())
        if doc is None:                                       # one line for the log, then the prices below stay
            self.error = why
            print(f"[saguaro] the OpenRouter prices did not come ({why}): the shipped prices stay", flush=True)
            return
        try:                                                  # the cache is next to the ledger's file; unwritable: this run still counts
            payload = {"fetched": time.time(), "as_of": doc["as_of"], "prices": doc["prices"]}
            tmp = self.live_file.with_name(self.live_file.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            os.replace(tmp, self.live_file)
        except OSError:
            pass
        self.error = None
        with self.lock:
            self.next_try = time.time() + self.FETCH_EVERY
            self.live_doc = doc

    def source(self) -> dict:
        """Where the default prices come from right now (the Savings line says it): "OpenRouter, <date>" or
        "built-in prices, <release>"."""
        live, doc = self.live, self.live_doc          # (read once: the fetch thread swaps the doc wholesale)
        if live and doc is not None:
            return {"from": "openrouter", "date": doc["as_of"], "fetched": doc.get("fetched")}
        return {"from": "built-in", "as_of": PRICES_AS_OF, "release": release_name()}

    def as_of(self) -> str:
        live, doc = self.live, self.live_doc
        if live and doc is not None:
            return doc["as_of"]
        if self.disk is not None:
            return self.disk["as_of"]
        return PRICES_AS_OF

    def reference(self, model: str | None) -> dict | None:
        """The model's default prices: the fetched list's entry whose "match" fits its name, then the file's,
        then the built-in one."""
        m = str(model or "")
        live_doc = self.live_doc if self.live else None      # (read once: the fetch thread swaps the doc wholesale)
        docs = ([live_doc] if live_doc else []) + ([self.disk] if self.disk else [])
        for doc in docs:
            for p in doc["prices"].values():
                if re.search(p["match"], m, re.I):
                    return {k: v for k, v in p.items() if k != "match"}
        return reference(model)


def deepseek_peak(t: float) -> bool:
    """DeepSeek's peak hours: Monday to Friday, 01:00-04:00 and 06:00-10:00 UTC."""
    g = time.gmtime(t)
    return g.tm_wday < 5 and (1 <= g.tm_hour < 4 or 6 <= g.tm_hour < 10)


def zero() -> dict:
    return {b: {"input": 0, "cached": 0, "output": 0, "requests": 0} for b in BANDS}


def bare_config_name(key: str) -> str:
    """A ledger key without its config-family prefixes (saguaro-, maya-, also stacked: maya-maya-l-hip.json)."""
    k = str(key)
    while k.startswith(("saguaro-", "maya-")):
        k = k.split("-", 1)[1]
    return k


def _fold_into(me: dict, old: dict) -> None:
    """One ledger entry folded into another: the counts summed per band, the earliest `since` kept.  fold_renamed's
    rule - and migrate()'s for the entries of the ledgers in the older locations."""
    if old.get("since") and (not me.get("since") or old["since"] < me["since"]):
        me["since"] = old["since"]
    for b, c in (old.get("bands") or {}).items():
        dst = me.setdefault("bands", {}).setdefault(b, {})
        for f, v in (c or {}).items():
            if isinstance(v, (int, float)):
                dst[f] = dst.get(f, 0) + v


def fold_renamed(models: dict, key: str, model) -> list:
    """C122 renamed maya-<x>.json to saguaro-<x>.json (and an older rename left maya-maya-<x>.json): fold the entries
    of THIS config kept under its older names into `key` - counts summed per band, the earliest `since` kept - and drop
    them. Only an entry of the same model (or one that names none) is folded, never another config's."""
    folded, want = [], bare_config_name(key)
    for k in [k for k in list(models) if k != key and bare_config_name(k) == want]:
        old = models.get(k) or {}
        if old.get("model") not in (None, model):
            continue
        me = models.setdefault(key, {"since": old.get("since") or time.time(), "bands": zero()})
        _fold_into(me, old)
        del models[k]
        folded.append(k)
    return folded


def old_places(path: Path, config: Path | None = None) -> list:
    """The places a ledger could be before the install's one state file: beside the running config, the configs
    folder, the install root - the state file itself and repeats left out."""
    here = str(Path(path))
    out, seen = [], {here}
    cands = []
    if config is not None:
        cands.append(Path(config).parent / FILE)
    cands += [ROOT / "configs" / FILE, ROOT / FILE]
    for p in cands:
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def _archive(p: Path) -> Path:
    """Keep an old file as <p>.migrated; an archive already there (a ledger reappearing at a path migrated before:
    restored from a backup, re-created by an older server) survives - the new copy gets a numbered suffix."""
    arch = Path(str(p) + ".migrated")
    n = 1
    while arch.exists():
        arch = Path(f"{p}.migrated.{n}")
        n += 1
    os.replace(p, arch)
    return arch


def migrate(path, config: Path | None = None, model=None, quant=None) -> list:
    """The start's migration into the install's one ledger: every token-savings.json in the old places (old_places:
    beside the running config, configs/, the install root) is folded into `path` - its entries re-keyed by model +
    quant (entry_key; an entry naming no model is the running config's, as fold_renamed's), counts summed per band
    and the earliest `since` kept, the page's prices and a saved live_prices switch taken when the new file has none
    yet - the openrouter-prices.json cached beside an old ledger moves beside the new file (kept as *.migrated
    when the new file has a cache of its own), and the old file is renamed *.migrated - never folded twice, and
    an archive already there survives (a file reappearing at a migrated path gets a numbered suffix).
    `path` None ("off") migrates nothing.  Returns the old files migrated."""
    if path is None:
        return []
    path = Path(path)
    moved = []
    for old in old_places(path, config):
        if not old.is_file():
            continue
        try:
            d = json.loads(old.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = None
        if isinstance(d, dict) and isinstance(d.get("models"), dict):
            try:
                doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            except (OSError, ValueError):
                doc = {}
            if not (isinstance(doc, dict) and isinstance(doc.get("models"), dict)):
                doc = {"since": time.time(), "models": {}}
            run_key = entry_key(model, quant)
            folded = []
            for k, e in (d.get("models") or {}).items():
                e = e if isinstance(e, dict) else {}
                dst = run_key if e.get("model") in (None, model) else entry_key(e.get("model"), e.get("quant"))
                me = doc["models"].setdefault(dst, {"since": e.get("since") or time.time(), "bands": zero()})
                _fold_into(me, e)
                for f in ("name_pretty", "name_quant"):     # (the page's name fields: the first entry that has them)
                    if e.get(f) and not me.get(f):
                        me[f] = e[f]
                if not me.get("model"):                     # (what the entry is priced by: lost here before 1.3.4-rc2)
                    me["model"] = model if dst == run_key else e.get("model")
                    if (quant if dst == run_key else e.get("quant")):
                        me["quant"] = quant if dst == run_key else e.get("quant")
                folded.append(k)
            for mk, pv in (d.get("prices") or {}).items():
                doc.setdefault("prices", {}).setdefault(mk, pv)
            if not isinstance(doc.get("live_prices"), bool) and isinstance(d.get("live_prices"), bool):
                doc["live_prices"] = d["live_prices"]
            if d.get("since") and (not doc.get("since") or d["since"] < doc["since"]):
                doc["since"] = d["since"]
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            os.replace(tmp, path)
            print(f"[saguaro] savings: {old} folded into {path}"
                  f" ({', '.join(folded) if folded else 'no entries'})", flush=True)
        live_old = old.with_name(LIVE_FILE)                 # (the cached fetch beside it moves the same way)
        if live_old.is_file():
            live_new = path.parent / LIVE_FILE
            if live_new.exists():                           # (the new file's own cache: the old one is kept as
                _archive(live_old)                          #  *.migrated instead of left beside the migrated ledger)
            else:
                live_new.parent.mkdir(parents=True, exist_ok=True)
                os.replace(live_old, live_new)
        _archive(old)                                       # (kept as *.migrated, never folded twice)
        moved.append(old)
    return moved


def open_ledger(config: Path, model, quant=None, names: tuple | None = None, supervised: bool = False,
                cfg_value=None) -> Ledger:
    """The Ledger a start opens for the running config - serve/server.py's main() calls this, and the wiring is
    pinned here: the install's one state file (ledger_path), every older place's ledger folded into it first
    (migrate - so the moved live-prices cache and the saved switch are what this Ledger reads), and the running
    entry keyed by model + quant (entry_key), not a config's file name.  live: live_enabled(cfg_value, saved) -
    F7's start's answer: the environment > the run config's "live_prices" > the ledger file's own switch."""
    led = ledger_path(config)
    migrate(led, config, model, quant)
    return Ledger(led, entry_key(model, quant), model, quant, names=names, config=config, supervised=supervised,
                  live=live_enabled(cfg_value, saved=saved_live(led)))


def cost(bands: dict, ref: dict | None) -> float | None:
    """The API's charge for these tokens, in dollars (None: no known price)."""
    if ref is None:
        return None
    usd = 0.0
    for b in BANDS:
        c = bands.get(b) or {}
        f = ref.get("peak", 1.0) if b == "peak" else 1.0
        usd += f * (c.get("input", 0) * ref["input"] + c.get("cached", 0) * ref["cached"]
                    + c.get("output", 0) * ref["output"]) / 1e6
    return usd


def tokens(bands: dict) -> dict:
    out = {"input": 0, "cached": 0, "output": 0, "requests": 0}
    for b in BANDS:
        for k in out:
            out[k] += int((bands.get(b) or {}).get(k, 0))
    return out


class Ledger:
    """The running model's count (`key`: entry_key(model, quant) - the model + quant, not a config's file name) and
    the others' from the file; one lock for both.

    PLAN-disk-stall-writes (issue #16): a finished request's count (`add`) never waits on the file - the totals are
    kept in memory and the write goes to this ledger's writer thread, coalesced (the latest totals win), at most
    every SAVE_EVERY_S seconds and at the stop (close/flush), atomically as before (temporary file + replace).  A
    request path that blocked on a slow disk's write stalled every chat on it; the settings paths (set_price,
    set_live, reset) still write at once - a person asked for that, not a client mid-stream."""

    SAVE_EVERY_S = 5.0                        # (the writer writes at most this often: coalescing window)

    def __init__(self, path: Path | None, key: str, model: str, quant: str | None = None,
                 names: tuple | None = None, prices: PriceBook | None = None,
                 config: Path | None = None, live: bool = False, supervised: bool = False):
        self.path = Path(path) if path else None
        self.key, self.model, self.quant = key, model, quant
        self.names = names                    # (/health's two parts (pretty, quant): what the page names the model with)
        self.config = Path(config) if config is not None else None      # (the run config: where "live_prices" is saved)
        self.supervised = bool(supervised)    # (a supervisor owns the configs: the switch's choice goes to the ledger file)
        self.book = prices if prices is not None else PriceBook(self.path.parent if self.path else None, live=live)
        self.lock = threading.Lock()
        self._cv = threading.Condition(self.lock)   # (the writer thread waits on it; `with self.lock` and `with
                                                     #  self._cv` are the same lock)
        self._io_lock = threading.Lock()      # (one file write at a time: the writer thread's and a settings save's)
        self._pending = False                 # (add() queued a count the file does not hold yet)
        self._doc_gen = 0                     # (bumped by every change of the doc: a write that raced one writes again)
        self._force = False                   # (flush(): write what is queued now, delay or not)
        self._closed = False                  # (close(): the last write, then the writer ends)
        self._writing = False                 # (the writer is inside its file write now)
        self._last_save = 0.0
        self._writer: threading.Thread | None = None
        self.save_failed = False                      # (one log line for a file that cannot be written, not one per request)
        self.started = time.time()
        self.start = zero()
        self.doc = {"since": time.time(), "models": {}}
        if self.path is not None:
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("models"), dict):
                    self.doc = d
            except (OSError, ValueError):
                pass
        folded = fold_renamed(self.doc["models"], key, model)   # (entries of this config under its older names)
        me = self.doc["models"].setdefault(key, {"since": time.time(), "bands": zero()})
        me.update(model=model, quant=quant)
        if names and names[0]:                         # (the two parts the page names this model with, as /health says
            me["name_pretty"], me["name_quant"] = str(names[0]), str(names[1] or "")
        else:                                          # (the config says nothing now: no old run's name beside it)
            me.pop("name_pretty", None)
            me.pop("name_quant", None)
        for b in BANDS:
            me["bands"].setdefault(b, zero()[b])
        if not isinstance(self.doc.get("prices"), dict):
            self.doc["prices"] = {}
        if folded:
            print(f"[saguaro] savings: {', '.join(folded)} folded into {key} (the config's older names)", flush=True)
            self._save()

    def price(self, model: str | None) -> dict | None:
        """The model's prices: the page's (Settings > Savings), else the file's / built-in ones; None: none known."""
        base = self.book.reference(model)
        own = self.doc.get("prices", {}).get(model or "")
        if not own:
            return base
        return {"api": (base or {}).get("api") or "your prices", **{k: v for k, v in (base or {}).items()
                                                                    if k == "peak"}, **own, "custom": True}

    @property
    def ref(self) -> dict | None:
        return self.price(self.model)

    def set_price(self, model: str, p: dict | None):
        """Settings > Savings: the model's own prices (None: back to the file's / built-in ones); every total follows."""
        model = str(model or "").strip()
        if not model or len(model) > 200:
            raise ValueError("which model's prices?")
        with self.lock:
            if p is None:
                self.doc["prices"].pop(model, None)
            else:
                self.doc["prices"][model] = check_price(model, p)
        self._save_now()

    def set_live(self, on: bool):
        """Settings > Savings: update the prices from OpenRouter once a day, or not (the shipped table only).
        Saved where the next start keeps it - the run config ("live_prices") when this server owns its configs, and
        under a supervisor (llama-swap), which owns them, the ledger file's own top-level "live_prices" (saved_live
        reads it back at the start, behind the environment and the config); on starts the fetch right away.
        SAGUARO_LIVE_PRICES beats this switch at runtime as it beats the config at the start: when it says 1/0
        and the switch asks for the other, the request is refused and nothing is written (docs/SETTINGS.md)."""
        on = bool(on)
        forced = env_live()
        if forced is not None and forced != on:
            raise ValueError(f"SAGUARO_LIVE_PRICES={1 if forced else 0} keeps the prices "
                             f"{'live' if forced else 'on the shipped table'} from the environment; "
                             "unset it to change that on the page")
        if self.supervised:
            # (the supervisor owns the run configs: the choice lives in the count file this server already writes;
            #  SAGUARO_SAVINGS_PATH "off" (no file) keeps it for this start only)
            if self.path is not None:
                with self.lock:
                    self.doc["live_prices"] = on
                self._save_now()
        elif self.config is not None:
            try:
                p = Path(self.config)
                cfg = json.loads(p.read_text(encoding="utf-8-sig"))
                cfg["live_prices"] = on
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                os.replace(tmp, p)
            except (OSError, ValueError) as e:
                raise ValueError(f"the setting could not be saved in the run config ({e})") from None
        self.book.set_live(on)

    def price_list(self) -> list:
        """Every model counted here (and the running one) with its prices and the built-in ones (Settings)."""
        seen = []
        for m in [self.model] + [entry_model(k, x) for k, x in self.doc["models"].items()] + list(self.doc["prices"]):
            if m and m not in seen:
                seen.append(m)
        out = []
        for m in seen:
            p, base = self.price(m), self.book.reference(m)
            out.append({"model": m, "api": (p or base or {}).get("api"), "custom": bool(p and p.get("custom")),
                        "running": m == self.model, "default": base,
                        **({k: p.get(k) for k in (*PRICE_KEYS, "peak")} if p else {k: None for k in (*PRICE_KEYS, "peak")}),
                        **self.name_fields(m)})
        return out

    def name_fields(self, model: str | None) -> dict:
        """The page's two name fields for a model counted here ({} when no run recorded them: the page keeps today's
        text).  Counted under the caller's lock; keyed on nothing new - the entry's model id, as the prices are.
        The running config's entry first: two configs of one model, and this run's name is the page's."""
        entries = self.doc["models"]
        for m in [entries.get(self.key)] + [x for k, x in entries.items() if k != self.key]:
            if m and m.get("model") == model and m.get("name_pretty"):
                return {"model_name_pretty": m["name_pretty"], "model_quant": m.get("name_quant") or ""}
        return {}

    def add(self, prompt_tokens: int, reused: int, output: int, now: float | None = None):
        """One finished request: `prompt_tokens` in all, `reused` of them from the conversation cache, `output` written.
        The count is kept in memory here; the file write goes to the writer thread (PLAN-disk-stall-writes: the
        request's stream and its `done` never wait on a disk that is behind)."""
        now = time.time() if now is None else now
        reused = max(0, min(int(reused or 0), int(prompt_tokens or 0)))
        fresh = max(0, int(prompt_tokens or 0) - reused)
        band = "peak" if self.ref and self.ref.get("peak") and deepseek_peak(now) else "base"
        with self.lock:
            for c in (self.doc["models"][self.key]["bands"][band], self.start[band]):
                c["input"] += fresh
                c["cached"] += reused
                c["output"] += int(output or 0)
                c["requests"] += 1
            self._doc_gen += 1
            if self.path is not None and not self._closed:
                self._pending = True
                self._ensure_writer()
            self._cv.notify_all()

    def _ensure_writer(self):
        """The writer thread up (the first count that needs the file starts it; a ledger that only ever reads never
        spawns one).  Called with the lock held."""
        if self._writer is None and not self._closed:
            self._writer = threading.Thread(target=self._save_loop, name="saguaro-savings", daemon=True)
            self._writer.start()

    def _save_loop(self):
        """The writer thread: the counts as they stand, at most every SAVE_EVERY_S seconds, coalesced - everything
        queued by then goes in the one write (the latest totals win).  A change of the doc during a write (another
        request's count, a settings save) makes the next write follow at once's end; the stop (close) writes what is
        left and ends."""
        while True:
            with self._cv:
                while not self._pending:
                    if self._closed:
                        return
                    self._cv.wait(0.5)
                if self._closed and not self._pending:
                    return
                wait_s = self.SAVE_EVERY_S - (time.time() - self._last_save)
                if wait_s > 0 and not (self._force or self._closed):
                    self._cv.wait(wait_s)
                    continue
                gen, doc = self._doc_gen, json.dumps(self.doc, indent=1)
                self._writing = True
            self._write_doc(doc)
            with self._cv:
                self._writing = False
                self._last_save = time.time()
                if self._doc_gen == gen:      # (nothing changed under the write: the file holds every count)
                    self._pending = False
                self._cv.notify_all()

    def flush(self, timeout: float = 30.0) -> bool:
        """Write whatever add() has queued now (the stop's last word, and the tests'): one coalesced write for
        everything queued, the delay waited out or not.  True when the file holds every count; False when the write
        was still running when the time was up (the writer goes on with it)."""
        with self._cv:
            if self._writer is None:
                return True
            self._force = True
            self._cv.notify_all()
            end = time.time() + timeout
            try:
                while self._pending or self._writing:
                    left = end - time.time()
                    if left <= 0:
                        return False
                    self._cv.wait(left)
                return True
            finally:
                self._force = False   # (a timed-out flush too: later counts go back to the coalescing window)

    def close(self):
        """The stop: write whatever is queued (coalesced), then end the writer.  Idempotent; the server's shutdown
        and atexit call this - the file then holds every count of the run."""
        with self._cv:
            if self._writer is None:
                self._closed = True
                return
            self._closed = True
            self._cv.notify_all()
            writer = self._writer
        writer.join(30.0)          # (the write is the disk's to pace; a stop waits for it, but never for ever)

    def _save_now(self, timeout: float = 30.0) -> bool:
        """A settings change (set_price, set_live, reset): queued like a count and written by the same writer thread
        - one writer, so no two writes ever race - and waited for: the file holds the change when this returns
        (a person asked for it; today's synchronous write blocked just as long, and no longer on a stalled disk
        than it did).  False when the write was still running when the time was up.  The caller holds no lock."""
        with self.lock:
            self._doc_gen += 1
            if self.path is None or self._closed:
                return True
            self._pending = True
            self._ensure_writer()
            self._cv.notify_all()
        return self.flush(timeout)

    def _save(self):
        if self.path is None:
            return
        with self._io_lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)   # (the install's state folder: made at the first save)
                tmp = self.path.with_name(self.path.name + ".tmp")
                tmp.write_text(json.dumps(self.doc, indent=1), encoding="utf-8")
                os.replace(tmp, self.path)
                self.save_failed = False
            except OSError as e:
                if not self.save_failed:
                    print(f"[saguaro] could not save the token count ({self.path.name}): {e}; the count is kept in memory "
                          "(SAGUARO_SAVINGS_PATH names another file, 'off' keeps none)", flush=True)
                self.save_failed = True
        self._last_save = time.time()

    def _write_doc(self, doc: str):
        """One write of a snapshot (the writer thread's): the temporary file and the replace, as _save does.  A
        failure is said once (save_failed), the count stays in memory."""
        with self._io_lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_name(self.path.name + ".tmp")
                tmp.write_text(doc, encoding="utf-8")
                os.replace(tmp, self.path)
                self.save_failed = False
            except OSError as e:
                if not self.save_failed:
                    print(f"[saguaro] could not save the token count ({self.path.name}): {e}; the count is kept in memory "
                          "(SAGUARO_SAVINGS_PATH names another file, 'off' keeps none)", flush=True)
                self.save_failed = True

    def summary(self) -> dict:
        """The sidebar's line (GET /metrics, every second): the total saved and this start's."""
        with self.lock:
            total = sum(cost(m.get("bands") or {}, self.price(entry_model(k, m))) or 0.0
                        for k, m in self.doc["models"].items())
            priced = any(self.price(entry_model(k, m)) for k, m in self.doc["models"].items())
            return {"usd": round(total, 6), "start_usd": round(cost(self.start, self.ref) or 0.0, 6), "priced": priced}

    def report(self) -> dict:
        """The breakdown (GET /api/savings): every model's tokens and dollars, this start's, the prices and whether
        the live OpenRouter prices are on.  The page asking is also what starts the daily fetch, when it is due and
        the setting is on - on its thread, never blocking this answer (serve/savings.py's PriceBook)."""
        self.book.refresh()
        with self.lock:
            models, total, refs = [], 0.0, {}
            for key, m in self.doc["models"].items():
                ref = self.price(entry_model(key, m))
                usd = cost(m.get("bands") or {}, ref)
                total += usd or 0.0
                if ref is not None:
                    refs[entry_model(key, m)] = ref
                models.append({"key": key, "model": entry_model(key, m), "quant": m.get("quant"), "since": m.get("since"),
                               "running": key == self.key, "tokens": tokens(m.get("bands") or {}),
                               "usd": None if usd is None else round(usd, 6),
                               **({"model_name_pretty": m["name_pretty"], "model_quant": m.get("name_quant") or ""}
                                  if m.get("name_pretty") else {})})
            models.sort(key=lambda x: (not x["running"], -(x["usd"] or 0)))
            me = self.ref
            start = cost(self.start, me)
            mine = self.doc["models"].get(self.key) or {}
            return {"usd": round(total, 6), "since": self.doc.get("since"), "prices_as_of": self.book.as_of(),
                    "prices_source": self.book.source(), "live": bool(self.book.live),
                    "start": {"model": self.model, "quant": self.quant, "started": self.started,
                              "tokens": tokens(self.start), "usd": None if start is None else round(start, 6),
                              **({"model_name_pretty": mine["name_pretty"], "model_quant": mine.get("name_quant") or ""}
                                 if mine.get("name_pretty") else {})},
                    "models": models,
                    "prices": [{**self.name_fields(k), "model": k, **v} for k, v in refs.items()] or
                              ([{"model": self.model, **me}] if me else []),
                    "price_list": self.price_list()}

    def reset(self):
        """Start over from $0: every model's count (this start's too).  The page's prices and the supervised switch's
        saved choice stay (they are settings, not counts)."""
        keep = {"live_prices": self.doc["live_prices"]} if isinstance(self.doc.get("live_prices"), bool) else {}
        with self.lock:
            self.doc = {"since": time.time(), "prices": self.doc.get("prices", {}), **keep,   # (the page's prices stay)
                        "models": {self.key: {"since": time.time(), "bands": zero(),
                                              "model": self.model, "quant": self.quant,
                                              **({"name_pretty": self.names[0], "name_quant": self.names[1] or ""}
                                                 if self.names and self.names[0] else {})}}}
            self.start = zero()
            self.started = time.time()
        self._save_now()
