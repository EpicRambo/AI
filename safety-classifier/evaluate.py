#!/usr/bin/env python3
"""Compare classifications with the expected answers and write a report.

Kept apart from classify.py so that the expected answers can stay sealed until
the classification is finished.

    python evaluate.py results/sample.csv samples/expected.csv
"""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

from classify import CATEGORY_NAMES, ERROR, ID_NAMES, INSUFFICIENT, ClassifierError, find_column, read_csv


def interval(correct, total):
    """95% Wilson interval: the range the true accuracy plausibly lies in."""
    z = 1.96
    p, d = correct / total, 1 + z * z / total
    mid = (p + z * z / (2 * total)) / d
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return mid - half, mid + half


def load_expected(path):
    header, rows = read_csv(path)
    id_col = find_column(header, ID_NAMES, path)
    cat_col = find_column(header, CATEGORY_NAMES, path)
    return {r[id_col].strip(): r[cat_col].strip() for r in rows}


def compare(predictions, expected):
    """Pair each expected answer with its prediction. A missing or failed one counts as wrong."""
    by_id = {r["Observation ID"]: r for r in predictions}
    unknown = set(by_id) - set(expected)
    if unknown:
        raise ClassifierError(f"No expected answer for {len(unknown)} observations, such as {sorted(unknown)[0]}")
    blank = {"Observation": "", "Justification": "Not classified", "Hazard category": ERROR}
    result = []
    for oid, want in expected.items():
        row = by_id.get(oid, blank)
        got = row["Hazard category"]
        result.append({"Observation ID": oid, "Observation": row["Observation"], "Expected": want,
                       "Actual": got, "Correct": "yes" if got.lower() == want.lower() else "no",
                       "Justification": row["Justification"]})
    return result


def report(pairs, times, info, args):
    total = len(pairs)
    correct = sum(p["Correct"] == "yes" for p in pairs)
    low, high = interval(correct, total)
    lines = [
        "# Classification results", "",
        f"- Model: {info.get('model', 'unknown')}",
        f"- Accuracy: **{correct / total:.1%}** ({correct} of {total})",
        f"- 95% confidence range: {low:.1%} to {high:.1%}",
        f"- Target of {args.target:.0%}: {'met' if correct / total >= args.target else 'not met'}",
        f"- Failed or missing: {sum(p['Actual'] == ERROR for p in pairs)}",
        f"- Wrongly answered \"{INSUFFICIENT}\": "
        f"{sum(p['Actual'] == INSUFFICIENT and p['Correct'] == 'no' for p in pairs)}",
        f"- Guessed where \"{INSUFFICIENT}\" was expected: "
        f"{sum(p['Expected'] == INSUFFICIENT and p['Correct'] == 'no' for p in pairs)}",
        "", "## Speed and cost", "",
    ]
    if times:
        mean = statistics.mean(times)
        p95 = sorted(times)[math.ceil(0.95 * len(times)) - 1]
        lines += [f"- Per observation: {mean:.2f} s mean, {statistics.median(times):.2f} s median, "
                  f"{p95:.2f} s at the 95th percentile",
                  f"- Per 1,000 observations: {mean * 1000 / 3600:.2f} hours"]
        if args.watts and args.price_per_kwh is not None:
            kwh = args.watts * mean * 1000 / 3.6e6
            lines.append(f"- Electricity per 1,000: {kwh:.2f} kWh, costing {kwh * args.price_per_kwh:.3f} "
                         f"(at {args.watts:g} W and {args.price_per_kwh:g} per kWh)")
        else:
            lines.append("- Electricity: add --watts and --price-per-kwh to estimate it")
    for s in info.get("sessions", []):
        if s.get("model_memory_mb"):
            # Ollama reports a GPU share even on a computer without one, so only trust it when a GPU was seen.
            share = f", {s['model_gpu_memory_mb'] / s['model_memory_mb']:.0%} of it on the GPU" if s.get("gpu") else ""
            lines.append(f"- Model memory: {s['model_memory_mb']:,} MB{share}")
        if s.get("gpu"):
            g = s["gpu"]
            lines.append(f"- GPU: {g['mean_load_percent']}% mean load, {g['peak_memory_mb']:,.0f} MB peak memory, "
                         f"{g['mean_power_watts']} W mean power")

    want, got = Counter(p["Expected"] for p in pairs), Counter(p["Actual"] for p in pairs)
    hit = Counter(p["Expected"] for p in pairs if p["Correct"] == "yes")
    lines += ["", "## By category", "",
              "Recall is the share of that category the model found. Precision is how often it was right when it chose it.",
              "", "| Category | Expected | Chosen | Recall | Precision |", "|---|---|---|---|---|"]
    for c in sorted(set(want) | set(got)):
        recall = f"{hit[c] / want[c]:.0%}" if want[c] else "-"
        precision = f"{hit[c] / got[c]:.0%}" if got[c] else "-"
        lines.append(f"| {c} | {want[c]} | {got[c]} | {recall} | {precision} |")

    mixed = Counter((p["Expected"], p["Actual"]) for p in pairs if p["Correct"] == "no")
    if mixed:
        lines += ["", "## Most common mix-ups", "", "| Expected | Model chose | Count |", "|---|---|---|"]
        lines += [f"| {a} | {b} | {n} |" for (a, b), n in mixed.most_common(15)]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("predictions", help="CSV written by classify.py")
    p.add_argument("expected", help="CSV with an observation ID and the expected category")
    p.add_argument("--target", type=float, default=0.80)
    p.add_argument("--watts", type=float, help="power the whole computer draws while classifying")
    p.add_argument("--price-per-kwh", type=float)
    args = p.parse_args(argv)
    try:
        rows = read_csv(args.predictions)[1]
        pairs = compare(rows, load_expected(args.expected))
        if not pairs:
            raise ClassifierError(f"{args.expected} contains no expected answers")
        path = Path(args.predictions)
        info_path = path.with_suffix(".run.json")
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        times = [float(r["Processing time (s)"]) for r in rows if r["Hazard category"] != ERROR]
        text = report(pairs, times, info, args)
        path.with_suffix(".report.md").write_text(text, encoding="utf-8")
        with open(path.with_suffix(".comparison.csv"), "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, [*pairs[0], "Cause of error"])
            writer.writeheader()
            writer.writerows(pairs)
        print(text)
        return 0
    except ClassifierError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
