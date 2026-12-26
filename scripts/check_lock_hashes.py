#!/usr/bin/env python3
"""Check that every file in the runtime lockfile still has its locked sha256 on its server (#12).

  scripts/check_lock_hashes.py [helper/ltx2-uv.lock]

Setup installs the runtime with `uv sync --frozen` from our lockfile, so a file that its server
replaced (PyTorch did, 2026-12-26) or removed breaks every fresh install. This reads the checksums
the package indexes publish, without downloading any package: PyPI's JSON API per release, and the
PyTorch indexes' "#sha256=" links per package. Exit 0 if all match, 1 if any file differs or is
missing (each printed), 2 if a server could not be read. Python 3.11+ (tomllib), stdlib only.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOCK = os.path.join(HERE, "..", "helper", "ltx2-uv.lock")


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "ltxag-lock-check"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return ""
            if attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
    return ""


def published(name: str, version: str, registry: str) -> dict[str, str]:
    """filename -> sha256 as the package's index publishes it today."""
    if registry.rstrip("/") == "https://pypi.org/simple":
        data = fetch(f"https://pypi.org/pypi/{name}/{version}/json")
        return {u["filename"]: u["digests"]["sha256"] for u in json.loads(data)["urls"]} if data else {}
    page = fetch(f"{registry.rstrip('/')}/{name}/")  # a PEP 503 index (download.pytorch.org)
    return {urllib.parse.unquote(fn): h for fn, h in re.findall(r'/([^/"#]+)#sha256=([0-9a-f]{64})', page)}


def main() -> int:
    lock_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LOCK
    with open(lock_path, "rb") as f:
        lock = tomllib.load(f)
    checked, bad, cache = 0, [], {}
    for pkg in lock["package"]:
        registry = pkg.get("source", {}).get("registry")
        if not registry:
            continue  # the LTX-2 workspace packages themselves (editable, no files)
        files = pkg.get("wheels", []) + ([pkg["sdist"]] if "sdist" in pkg else [])
        key = (pkg["name"], pkg["version"], registry)
        try:
            if key not in cache:
                cache[key] = published(*key)
        except OSError as exc:
            print(f"could not read the index for {pkg['name']} {pkg['version']}: {exc}", file=sys.stderr)
            return 2
        for f in files:
            if "url" not in f or "hash" not in f:
                continue
            fn = urllib.parse.unquote(f["url"].rsplit("/", 1)[1])
            want = f["hash"].split(":", 1)[1]
            have = cache[key].get(fn)
            checked += 1
            if have != want:
                bad.append(f"{fn}: locked {want[:16]}..., server {have[:16] + '...' if have else 'MISSING'}")
    for line in bad:
        print("MISMATCH " + line)
    print(f"{checked} files checked, {len(bad)} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
