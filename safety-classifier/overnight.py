#!/usr/bin/env python3
"""Compare several local models on the same observations, unattended.

Starts its own private copy of Ollama, so no system service is changed. If a
model fails, it carries on with the next. Whatever happens, it finishes by
running the --resume command, so a program paused for the test comes back.

    python3 overnight.py samples/observations.csv samples/expected.csv results/overnight
"""

import argparse
import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from classify import ERROR, HERE, INSUFFICIENT, ClassifierError, LocalModel, load_observations, read_csv
from evaluate import compare, interval, load_expected

DEFAULT_CONFIGS = ["gemma4:e4b-it-qat", "gemma4:e4b-it-qat+think", "gemma4:12b-it-qat", "qwen3:8b", "qwen3:8b+think"]


def log(message):
    print(f"{datetime.now():%H:%M:%S}  {message}", flush=True)


def on_terminate(signum, frame):
    # Turn "please stop" into an exception, so that the clean-up below still runs.
    raise SystemExit(f"Stopped by signal {signum}")


def shell(command):
    return subprocess.run(command, shell=True, timeout=300).returncode == 0


def gpu_status():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "no NVIDIA GPU found"


def start_ollama(args, folder):
    address = f"127.0.0.1:{args.port}"
    env = {**os.environ, "OLLAMA_HOST": address, "OLLAMA_NO_CLOUD": "1",
           "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NUM_PARALLEL": "1"}
    if args.model_dir:
        env["OLLAMA_MODELS"] = str(Path(args.model_dir).expanduser().resolve())
    server = LocalModel(f"http://{address}", "", timeout=5)
    try:
        server.call("/api/version")
    except ClassifierError:
        pass
    else:
        raise ClassifierError(f"Something is already running on port {args.port}. Choose another --port")
    with open(folder / "ollama.log", "a") as output:
        process = subprocess.Popen([args.ollama, "serve"], env=env, stdout=output, stderr=output)
    for _ in range(60):
        time.sleep(1)
        if process.poll() is not None:
            break
        try:
            server.call("/api/version")
            return process, env
        except ClassifierError:
            continue
    stop(process)
    raise ClassifierError(f"Ollama did not start. See {folder / 'ollama.log'}")


def stop(process):
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()


def installed(args):
    names = {m["name"] for m in LocalModel(f"http://127.0.0.1:{args.port}", "").call("/api/tags").get("models", [])}
    return names | {n.removesuffix(":latest") for n in names}


def download(args, env, models):
    """Download what is missing and return the models that are ready."""
    for model in models:
        if model in installed(args):
            continue
        if not args.pull:
            log(f"{model} is not installed, so it will be skipped. Add --pull to download it")
            continue
        for attempt in (1, 2, 3):
            log(f"Downloading {model} (attempt {attempt})")
            if subprocess.run([args.ollama, "pull", model], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0:
                break
            time.sleep(10)
        else:
            log(f"Could not download {model}")
    return [m for m in models if m in installed(args)]


def file_name(config):
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in config)


def run_config(config, args, folder, deadline):
    """Classify everything with one configuration. Returns a short status."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "not run, out of time"
    model, _, mode = config.partition("+")
    command = [sys.executable, str(HERE / "classify.py"), args.observations,
               str(folder / f"{file_name(config)}.csv"), "--model", model,
               "--framework", str(args.framework), "--url", f"http://127.0.0.1:{args.port}"]
    if mode == "think":
        command.append("--think")
    with open(folder / f"{file_name(config)}.log", "a") as output:
        process = subprocess.Popen(command, stdout=output, stderr=output)
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            return "stopped, out of time"
        finally:
            if process.poll() is None:
                stop(process)
    return {0: "finished", 1: "finished, some reports failed"}.get(code, "failed, see its log")


def summarise(configs, statuses, expected, folder):
    rows, answers, texts = [], {}, {}
    for config in configs:
        row = {"Model": config, "Status": statuses.get(config, "not run")}
        path = folder / f"{file_name(config)}.csv"
        results = read_csv(path)[1] if path.exists() else []
        if results:
            pairs = compare(results, expected)
            texts.update({p["Observation ID"]: p["Observation"] for p in pairs if p["Observation"]})
            answers[config] = {p["Observation ID"]: p for p in pairs}
            correct = sum(p["Correct"] == "yes" for p in pairs)
            low, high = interval(correct, len(pairs))
            vague = [p for p in pairs if p["Expected"] == INSUFFICIENT]
            times = [float(r["Processing time (s)"]) for r in results if r["Hazard category"] != ERROR]
            row.update({
                "Correct": f"{correct} of {len(pairs)}",
                "Accuracy": f"{correct / len(pairs):.1%}",
                "95% range": f"{low:.0%} to {high:.0%}",
                "Vague reports spotted": f"{sum(p['Correct'] == 'yes' for p in vague)} of {len(vague)}",
                "Clear reports called vague": sum(
                    p["Actual"] == INSUFFICIENT and p["Expected"] != INSUFFICIENT for p in pairs),
                "Failed or missing": sum(p["Actual"] == ERROR for p in pairs),
                "Mean seconds": f"{statistics.mean(times):.2f}" if times else "",
                "Slowest seconds": f"{max(times):.2f}" if times else "",
            })
            info = json.loads(path.with_suffix(".run.json").read_text(encoding="utf-8"))
            gpu = info["sessions"][-1].get("gpu")
            if gpu:
                row.update({"Peak GPU memory (MB)": round(gpu["peak_memory_mb"]),
                            "Mean GPU power (W)": gpu["mean_power_watts"]})
        rows.append(row)

    columns = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["# Model comparison", "", f"Written {datetime.now():%Y-%m-%d %H:%M}. {len(expected)} observations.", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    lines += ["", "Models whose 95% ranges overlap a lot may not really differ. A failed or missing report counts as wrong.", ""]

    wrong = [i for i in expected if any(a[i]["Correct"] == "no" for a in answers.values())]
    all_wrong = [i for i in wrong if all(a[i]["Correct"] == "no" for a in answers.values())]
    if len(answers) > 1 and all_wrong:
        lines += ["## Wrong in every model", "",
                  "Check these first. The expected answer or the category definitions may be the problem.", ""]
        lines += [f"- {i}: {texts.get(i, '')} (expected {expected[i]})" for i in all_wrong]
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(folder / "mistakes.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Observation ID", "Observation", "Expected"]
                        + [h for c in answers for h in (c, f"{c} justification")] + ["Cause of error"])
        for i in wrong:
            writer.writerow([i, texts.get(i, ""), expected[i]]
                            + [v for a in answers.values() for v in (a[i]["Actual"], a[i]["Justification"])] + [""])
    log(f"Summary: {folder / 'summary.md'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("observations")
    p.add_argument("expected")
    p.add_argument("folder", help="folder for the results")
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="models to compare; add +think for thinking on")
    p.add_argument("--framework", default=HERE / "framework.csv")
    p.add_argument("--pull", action="store_true", help="download missing models first")
    p.add_argument("--pull-only", action="store_true", help="download missing models, then stop")
    p.add_argument("--pause", help="command that frees the graphics card before the test")
    p.add_argument("--resume", help="command that puts things back afterwards")
    p.add_argument("--hours", type=float, default=7, help="stop testing after this long")
    p.add_argument("--port", type=int, default=11435)
    p.add_argument("--ollama", default="ollama", help="path of the ollama program")
    p.add_argument("--model-dir", help="where to keep the models")
    args = p.parse_args(argv)
    args.pull = args.pull or args.pull_only
    if bool(args.pause) != bool(args.resume):
        p.error("--pause and --resume must be used together")

    signal.signal(signal.SIGTERM, on_terminate)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # Keep going when the SSH connection closes.

    deadline = time.monotonic() + args.hours * 3600
    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    process, paused, code, statuses = None, False, 0, {}
    try:
        # Everything that can be checked is checked before anything is paused.
        expected = load_expected(args.expected)
        ids = {i for i, _ in load_observations(args.observations)}
        if ids != set(expected):
            raise ClassifierError("The observations and the expected answers do not have the same IDs")
        if not shutil.which(args.ollama):
            raise ClassifierError(f"Cannot find the ollama program: {args.ollama}")
        process, env = start_ollama(args, folder)
        ready = download(args, env, list(dict.fromkeys(c.partition("+")[0] for c in args.configs)))
        if not ready:
            raise ClassifierError("None of the models is installed")
        if args.pull_only:
            log(f"Ready: {', '.join(ready)}")
            return 0 if len(ready) == len({c.partition('+')[0] for c in args.configs}) else 1

        log(f"Graphics card before: {gpu_status()}")
        if args.pause:
            paused = True
            log("Pausing the program that is using the graphics card")
            if not shell(args.pause):
                raise ClassifierError("The pause command failed, so nothing was tested")
            time.sleep(5)
            log(f"Graphics card after pausing: {gpu_status()}")

        for config in args.configs:
            log(f"Testing {config}")
            try:
                statuses[config] = (run_config(config, args, folder, deadline)
                                    if config.partition("+")[0] in ready else "not installed")
            except Exception:
                traceback.print_exc()
                statuses[config] = "failed"
            log(f"{config}: {statuses[config]}")
        code = 0 if all(s.startswith("finished") for s in statuses.values()) else 1
    except (ClassifierError, subprocess.TimeoutExpired) as e:
        log(f"Error: {e}")
        code = 2
    except (SystemExit, KeyboardInterrupt) as e:
        log(f"Stopping early. {e}")
        code = 130
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if process:
            stop(process)
        if paused:
            try:
                restored = shell(args.resume)
            except subprocess.TimeoutExpired:
                restored = False
            log("The paused program is back" if restored else f"COULD NOT RESTORE. Run this by hand: {args.resume}")
            if not restored:
                code = 3
        if statuses:
            try:
                summarise(args.configs, statuses, expected, folder)
            except Exception:
                traceback.print_exc()
                code = code or 1
        log(f"Done, exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
