#!/usr/bin/env python3
"""Unload whatever a local llama.cpp router has loaded, and load the same models again later.

    python3 llama_server.py pause  results/loaded.json
    python3 llama_server.py resume results/loaded.json

Give these to overnight.py as --pause and --resume. If the server needs a key,
put it in the LLAMA_API_KEY environment variable.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def call(url, body=None):
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLAMA_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['LLAMA_API_KEY']}"
    data = None if body is None else json.dumps(body).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=60) as response:
        return json.load(response)


def states(url):
    """Return {model: status}."""
    models = call(f"{url}/models")["data"]
    if any("status" not in m for m in models):
        raise RuntimeError("this llama.cpp server is not in router mode, so it cannot unload its model")
    return {m["id"]: m["status"]["value"] for m in models}


def wait_for(url, models, wanted, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        now = states(url)
        if all(now.get(m) in wanted for m in models):
            return
        time.sleep(1)
    raise RuntimeError(f"timed out. Now: {states(url)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=["pause", "resume"])
    p.add_argument("file", type=Path, help="where to remember the loaded models")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    args = p.parse_args(argv)
    try:
        if args.action == "pause":
            args.file.unlink(missing_ok=True)
            loaded = [m for m, s in states(args.url).items() if s in ("loaded", "loading", "sleeping")]
            args.file.parent.mkdir(parents=True, exist_ok=True)
            args.file.write_text(json.dumps(loaded))  # Remembered before anything is unloaded.
            for model in loaded:
                call(f"{args.url}/models/unload", {"model": model})
            wait_for(args.url, loaded, {"unloaded"}, 120)
            print("Unloaded:", ", ".join(loaded) or "nothing was loaded")
        elif not args.file.exists():
            print("Nothing was unloaded, so there is nothing to load again")
        else:
            loaded = json.loads(args.file.read_text())
            now = states(args.url)
            for model in loaded:
                if now.get(model) not in ("loaded", "loading"):
                    call(f"{args.url}/models/load", {"model": model})
            wait_for(args.url, loaded, {"loaded", "sleeping"}, 240)
            print("Loaded again:", ", ".join(loaded) or "nothing to load")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, urllib.error.URLError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
