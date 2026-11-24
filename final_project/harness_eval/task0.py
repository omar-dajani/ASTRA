"""Task 0: run RUSH Lab's reference harnesses on our 5 plugin tasks, for each model, and save every figure.

Run it on the computer where RUSH Lab is open and signed in, from a NanoAgent checkout's environment:

    cd ~/Documents/final-project/nanoagent/nanoagent
    uv run python ../../harness_eval/task0.py --models deepseek/deepseek-v4-flash-0731 --trials 3

Each run is one Harness-tab session (the same API `nanoagent harness ... prompt=...` uses), worked on your own RUSH Lab worker
through RUSH's gateway. For each run it saves, under --out/<plugin>/<harness>/<model>/trial<k>/:
  attempt.json     the sealed attempt: status, reason, verdict and metrics (input, output, cache-read tokens, elapsed ms)
  accounting.json  every model call the gateway admitted, with its tokens and cost
  events.jsonl     the attempt's recording (model calls, tool calls, the answer, the verdict)
and appends one summary row to --out/results.jsonl. Runs already in results.jsonl are skipped, so it resumes after a stop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

from nanoagent.cli.harness import START_TIMEOUT_S, app_data, checked, connection, events, find_lab, find_plugin, sealed

# One fixed request per task: the same text for every harness, model and trial.
PROMPTS = {
    "mbpp-verified-solver": ("solve-problem", "Run the solve-problem task on MBPP task id 11"),
    "mbpp-concept-tagger": ("tag-concepts", "Run the tag-concepts task on MBPP task ids 11, 40, 173, 367 and 400"),
    "prompt-context-packer": ("pack-context", "Run the pack-context task on query q02 for a beginner"),
    "retrieval-metrics-auditor": ("audit-run", "Run the audit-run task on run-02-lsh-ast-t05"),
    "llm-trace-auditor": ("audit-trace", "Run the audit-trace task on trace-05-judge"),
}


def summary(plugin: str, task: str, harness: str, model: str, trial: int, prompt: str, attempt: dict[str, Any],
            accounting: dict[str, Any], recording: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = attempt.get("metrics") or {}
    execution = attempt.get("execution") or {}
    return {
        "plugin": plugin, "task": task, "harness": harness, "model": model, "trial": trial, "prompt": prompt,
        "attempt_id": attempt.get("attempt_id"),
        "status": execution.get("status"), "reason": execution.get("reason"),
        "verdict": attempt.get("verdict"), "explanation": attempt.get("explanation"), "verifier_error": attempt.get("verifier_error"),
        "success": attempt.get("verdict") == "pass",
        "input_tokens": metrics.get("input_tokens"), "output_tokens": metrics.get("output_tokens"),
        "cache_read_tokens": metrics.get("cache_read_tokens"), "cache_write_tokens": metrics.get("cache_write_tokens"),
        "total_tokens": metrics.get("total_tokens"), "elapsed_ms": metrics.get("elapsed_ms"),
        "model_calls": (accounting.get("totals") or {}).get("calls"), "cost_usd": (accounting.get("totals") or {}).get("settled_usd"),
        "events": len(recording),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True, help="comma-separated OpenRouter model ids, e.g. deepseek/deepseek-v4-flash-0731")
    parser.add_argument("--harnesses", default="nanoagent", help="comma-separated reference harnesses (nanoagent, claude-code, codex, pi, hermes, dsh)")
    parser.add_argument("--plugins", default=",".join(PROMPTS), help="comma-separated plugin ids")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "task0"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "results.jsonl"
    # An attempt RUSH marked interrupted (the app or worker stopped mid-run) is run again; every other outcome is kept.
    rows = [json.loads(line) for line in table.read_text().splitlines()] if table.exists() else []
    done = {(r["plugin"], r["harness"], r["model"], r["trial"]) for r in rows if r["status"] != "interrupted"}

    _, site, token = connection(find_lab(app_data()))
    with httpx.Client(base_url=site, headers={"Authorization": f"Bearer {token}", "Origin": site}, timeout=60.0) as rush:
        for trial in range(1, args.trials + 1):  # trials outermost, so a partial batch still covers every cell
            for model in args.models.split(","):
                for harness in args.harnesses.split(","):
                    for plugin in args.plugins.split(","):
                        if (plugin, harness, model, trial) in done:
                            continue
                        task, prompt = PROMPTS[plugin]
                        prefix, _ = find_plugin(rush, plugin, None)
                        print(f"{plugin} · {harness} · {model} · trial {trial}: starting", flush=True)
                        body = {"plugin_id": plugin, "harness": harness, "interactive": False, "task_id": task, "text": prompt, "model": model}
                        for attempt_no in range(1, 4):  # RUSH's server sometimes answers 504 while it is busy: wait and ask again
                            try:
                                started = checked(rush.post(f"{prefix}/benchmark/sessions", json=body, timeout=START_TIMEOUT_S))
                                break
                            except (SystemExit, httpx.HTTPError) as error:
                                print(f"  RUSH did not start the run ({str(error)[:120]}); try {attempt_no} of 3", flush=True)
                                if attempt_no == 3:
                                    raise
                                time.sleep(60)
                        path = f"{prefix}/benchmark/attempts/{started['attempt_id']}"
                        attempt = sealed(rush, path)
                        accounting = checked(rush.get(f"{path}/accounting"))
                        recording = events(rush, f"{path}/events")
                        folder = out / plugin / harness / model.replace("/", "_") / f"trial{trial}"
                        if folder.exists():  # an interrupted earlier try: keep it beside the new one
                            folder.rename(folder.with_name(f"{folder.name}-interrupted-{int(time.time())}"))
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / "attempt.json").write_text(json.dumps(attempt, indent=2))
                        (folder / "accounting.json").write_text(json.dumps(accounting, indent=2))
                        (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in recording))
                        row = summary(plugin, task, harness, model, trial, prompt, attempt, accounting, recording)
                        with table.open("a") as sink:
                            sink.write(json.dumps(row) + "\n")
                        print(f"  -> {row['verdict'] or row['status']} · {row['elapsed_ms']} ms · in {row['input_tokens']} "
                              f"(cached {row['cache_read_tokens']}) · out {row['output_tokens']}", flush=True)
                        time.sleep(2)


if __name__ == "__main__":
    main()
