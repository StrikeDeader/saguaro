"""tools/saguaro_top/fetch.py - the two endpoints (CLI1 step 4).

GET /metrics and GET /health on the engine server's own port: both answer from the server's
bookkeeping, so saguaro monitor never wakes an unloaded model.  /metrics needs the API key when the
server has one (x-api-key, like serve/server.py's _authorized); /health is open.  Every failure -
refused, timeout, HTTP 4xx/5xx, junk body - comes back as FetchError with a short message; the run
loop shows "disconnected" in place and never crashes.

The key: --key, else the "api_key" of a --config JSON (a list or "k1,k2" - the first one), else
SAGUARO_API_KEY.  "none" (the serve config's chosen-no-key spelling) means no key.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class FetchError(Exception):
    pass


def get_json(url: str, api_key: str | None = None, timeout: float = 4.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "saguaro-monitor"})
    if api_key:
        req.add_header("x-api-key", api_key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise FetchError(f"HTTP {e.code} from {url}") from e
    except urllib.error.URLError as e:
        raise FetchError(f"{url}: {e.reason}") from e
    except (TimeoutError, OSError) as e:
        raise FetchError(f"{url}: {e}") from e
    try:
        return json.loads(body)
    except ValueError as e:
        raise FetchError(f"{url}: not JSON") from e


def pick_config(config_path: str | None) -> dict:
    """The run config JSON (the installed saguaro-<model>.json) as a dict: it carries "port"
    and "api_key".  {} when there is no --config or the file cannot be read - the same quiet
    rule pick_key has always had."""
    if not config_path:
        return {}
    try:
        with open(config_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return {}
    return cfg if isinstance(cfg, dict) else {}


def pick_key(explicit: str | None, config_path: str | None, env: dict | None = None) -> str | None:
    env = os.environ if env is None else env
    raw: object = explicit
    if not raw and config_path:
        raw = pick_config(config_path).get("api_key", "")
    if not raw:
        raw = env.get("SAGUARO_API_KEY", "")
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    key = str(raw).split(",")[0].strip()
    if not key or key.lower() == "none":
        return None
    return key
