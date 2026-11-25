"""Summarize the benchmark runs (results/runs/<plugin>/trial<N>/runs.json) per task and variant.

    python3 summarize.py            # prints the table and writes results/summary.csv

Each case counts once, with its last attempt (RUSH Lab retries a case that ends in worker_error). A case with no verdict
is left out of the pass rate and the means. Standard library only.
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {"mbpp-verified-solver": "solve-problem", "mbpp-concept-tagger": "tag-concepts", "prompt-context-packer": "pack-context",
         "retrieval-metrics-auditor": "audit-run", "llm-trace-auditor": "audit-trace"}


def variant(harness: str) -> str:
    return harness.split()[-1] if harness.startswith("rush astra") else harness  # `rush astra --variant stop` -> stop


def cases(root: Path = HERE / "results" / "runs") -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/trial[0-9]/runs.json")):
        plugin, trial = path.parts[-3], int(path.parts[-2].removeprefix("trial"))
        for run in json.loads(path.read_text())["runs"]:
            last: dict[str, dict] = {}
            for attempt in run["attempts"]:
                if attempt["case_id"] not in last or attempt["attempt_no"] > last[attempt["case_id"]]["attempt_no"]:
                    last[attempt["case_id"]] = attempt
            for case_id, attempt in last.items():
                m = attempt["metrics"] or {}
                rows.append({"plugin": plugin, "task": TASKS.get(plugin, plugin), "variant": variant(run["harness"]), "trial": trial,
                             "case": case_id, "verdict": attempt["verdict"], "input_tokens": m.get("input_tokens"),
                             "output_tokens": m.get("output_tokens"), "cache_read_tokens": m.get("cache_read_tokens"),
                             "model_calls": m.get("model_calls"), "elapsed_s": (m.get("elapsed_ms") or 0) / 1000 or None})
    return rows


def summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["verdict"] in ("pass", "fail") and row["input_tokens"] is not None:
            groups[(row["task"], row["variant"])].append(row)
    out = []
    for (task, var), xs in sorted(groups.items()):
        trials = sorted({x["trial"] for x in xs})
        per_trial = [st.mean(x["input_tokens"] for x in xs if x["trial"] == t) for t in trials]
        out.append({"task": task, "variant": var, "scored": len(xs), "passed": sum(x["verdict"] == "pass" for x in xs),
                    "input_tokens": round(st.mean(x["input_tokens"] for x in xs)),
                    "input_tokens_trial_min": round(min(per_trial)), "input_tokens_trial_max": round(max(per_trial)),
                    "output_tokens": round(st.mean(x["output_tokens"] for x in xs)),
                    "model_calls": round(st.mean(x["model_calls"] for x in xs), 1),
                    "elapsed_s": round(st.mean(x["elapsed_s"] for x in xs), 1)})
    base = {r["task"]: r["input_tokens"] for r in out if r["variant"] == "base"}
    for r in out:
        r["input_vs_base"] = "" if r["variant"] == "base" or r["task"] not in base else f"{r['input_tokens'] / base[r['task']] - 1:+.0%}"
    return out


def main() -> None:
    table = summary(cases())
    path = HERE / "results" / "summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for r in table:
        print(f"{r['task']:14} {r['variant']:9} {r['passed']}/{r['scored']}  in {r['input_tokens']:>7,} "
              f"(trials {r['input_tokens_trial_min']:,}-{r['input_tokens_trial_max']:,})  out {r['output_tokens']:>6,}  "
              f"calls {r['model_calls']:>4}  {r['elapsed_s']:>6} s  {r['input_vs_base']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
