"""Task 0 on a second model: our 5 tasks, run by unmodified NanoAgent on a Gemini model through Google's
OpenAI-compatible endpoint, 3 trials each.

RUSH Lab only offers DeepSeek V4 Flash, so this runs on your own computer instead. It uses NanoAgent's own task runner
(the code behind `nanoagent plugin agent`): the plugin's reference tool pins the answer, the agent works the task with the
plugin's tools and a submit tool, and the plugin's verifier judges it, the same steps as a Harness-tab run. Only the model
endpoint differs. The stop rule and the MinHash filter stay off.

    cd ~/Documents/final-project/nanoagent/nanoagent
    read -s "GEMINI_API_KEY?Gemini key: " && export GEMINI_API_KEY      # typed, never saved or shown
    uv run python ../../harness_eval/task0_gemini.py --list-models       # which models your key can use
    uv run python ../../harness_eval/task0_gemini.py --model gemini-2.5-flash --trials 3

The plugins are cloned from GitHub into --plugins (once). For each run it saves, under --out/<plugin>/<model>/trial<k>/:
verdict.json, messages.json (the conversation, as ATIF) and run.json (tokens, calls, latency), and appends one row to
--out/results.jsonl. Runs already there are skipped, so the same command resumes. At the end it prints the Task 0 tables.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
KEY_ENV = "GEMINI_API_KEY"
# The same five requests as the DeepSeek Task 0 (report section 0), as the task inputs RUSH Lab pinned from them.
TASKS = {
    "mbpp-verified-solver": ("solve-problem", {"task_id": 11}),
    "mbpp-concept-tagger": ("tag-concepts", {"task_ids": [11, 40, 173, 367, 400]}),
    "prompt-context-packer": ("pack-context", {"query_id": "q02", "skill_level": "beginner"}),
    "retrieval-metrics-auditor": ("audit-run", {"run_id": "run-02-lsh-ast-t05"}),
    "llm-trace-auditor": ("audit-trace", {"trace_id": "trace-05-judge"}),
}
# RUSH Lab's benchmark limits (report section 5), so the agent has the same room as on DeepSeek.
MAX_STEPS, MAX_TOKENS, TOOL_TIMEOUT_S = 50, None, 120.0


def list_models() -> None:
    from openai import OpenAI

    client = OpenAI(base_url=ENDPOINT, api_key=os.environ[KEY_ENV])
    for model in sorted(m.id.removeprefix("models/") for m in client.models.list()):
        if "gemini" in model:
            print(model)


def clone(plugins: Path) -> None:
    plugins.mkdir(parents=True, exist_ok=True)
    for plugin in TASKS:
        if not (plugins / plugin / "nanoagent.yaml").exists():
            print(f"cloning {plugin}", flush=True)
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", f"https://github.com/aneesha2500/{plugin}.git"],
                           cwd=plugins, check=True)


def run_one(plugin_dir: Path, task_id: str, arguments: dict[str, Any], model: str, home: Path) -> dict[str, Any]:
    """One task run, judged by the plugin's verifier: NanoAgent's PluginAgent.main with Gemini as the model."""
    from nanoagent.core.agent import Agent
    from nanoagent.plugin import load_manifest
    from nanoagent.plugin.tasks import run_task
    from nanoagent.runtime.build import build_agent
    from nanoagent.runtime.config import AgentConfig, AgentDefinitionConfig, ModelConfig
    from nanoagent.trajectory.atif import to_atif

    manifest = load_manifest(plugin_dir)
    task = manifest.task(task_id)
    model_config = ModelConfig(
        model=model, provider="openrouter", base_url=ENDPOINT, api_key=os.environ[KEY_ENV],
        aws_region=None, aws_profile=None, temperature=None, max_tokens=MAX_TOKENS,
        request_timeout=300.0, max_retries=6, extra_body=[], input_price=0.0, output_price=0.0,
    )

    def make_agent(system_prompt: str) -> Agent:
        agent = AgentConfig(system_prompt=system_prompt, max_steps=MAX_STEPS, cost_limit=None, token_limit=None,
                            context_window=None, hooks=[], skills=None, context_files=[], events=None)
        built = build_agent(AgentDefinitionConfig(model=model_config, agent=agent, tools=[], tools_dir=None, allowed_tools=None))
        run = built.run

        async def keep(*args: Any, **kwargs: Any) -> Any:  # keep the run's tokens even when the task then fails
            result = await run(*args, **kwargs)
            runs.append(result)
            return result

        built.run = keep  # type: ignore[method-assign]
        return built

    runs: list[Any] = []
    log: list[str] = []

    def on_event(kind: str, data: dict[str, Any]) -> None:
        if kind == "task.tool":
            line = f"tool: {data['name']}{' ERROR' if data['isError'] else ''}"
        elif kind == "task.verdict":
            line = f"verdict: {'valid' if data['valid'] else 'INVALID'} ({data['score']:.2f}) {data['message']}"
        else:
            return
        log.append(line)
        print("    " + line, flush=True)

    workspace = home / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    error = None
    try:
        outcome = asyncio.run(run_task(manifest, task, arguments, workspace, make_agent=make_agent, make_decider=None,
                                       timeout=TOOL_TIMEOUT_S, on_event=on_event, stage=lambda folder: None))
    except Exception as exc:  # the API refused, or the run crashed: keep it as a failed run with its reason
        outcome, error = None, f"{type(exc).__name__}: {exc}"
        (home / "error.txt").write_text(traceback.format_exc())
    elapsed = time.monotonic() - started

    result = outcome.agent if outcome else (runs[-1] if runs else None)
    usage = result.usage if result else {}
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    # Gemini may count its thinking tokens in total_tokens but not in completion_tokens: output is everything generated.
    output = max(completion, usage.get("total_tokens", 0) - prompt)
    verdict = outcome.verdict.to_dict() if outcome else {"valid": False, "score": 0.0, "message": error, "details": {}}
    if result is not None:
        (home / "messages.json").write_text(json.dumps(
            to_atif(result, session_id=str(uuid.uuid4()), harness="nanoagent", harness_version=None, model=model), indent=2))
    (home / "verdict.json").write_text(json.dumps(verdict, indent=2))
    row = {
        "plugin": manifest.id, "plugin_version": manifest.version, "task": task_id, "model": model, "arguments": arguments,
        "success": bool(verdict.get("valid")), "score": verdict.get("score"), "message": verdict.get("message"),
        "error": error or (result.error if result else None),
        "stop_reason": result.stop_reason.value if result else "error",
        "model_calls": result.steps if result else 0,
        "input_tokens": prompt, "cached_tokens": usage.get("cached_tokens", 0), "output_tokens": output,
        "reasoning_tokens": usage.get("reasoning_tokens"), "latency_s": round(elapsed, 1),
        "tools": [line.removeprefix("tool: ") for line in log if line.startswith("tool: ")],
    }
    (home / "run.json").write_text(json.dumps(row, indent=2))
    return row


def tables(rows: list[dict[str, Any]]) -> None:
    for plugin, (task_id, _) in TASKS.items():
        mine = sorted((r for r in rows if r["plugin"] == plugin), key=lambda r: (r["model"], r["trial"]))
        if not mine:
            continue
        print(f"\n{task_id} ({plugin})")
        print("| Trial | Model | Cached | Input | Output | Calls | Result | Where and why it failed | Time (s) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in mine:
            why = "—" if r["success"] else (r["error"] or r["message"] or r["stop_reason"])
            print(f"| {r['trial']} | {r['model']} | {r['cached_tokens']:,} | {r['input_tokens']:,} | {r['output_tokens']:,} | "
                  f"{r['model_calls']} | {'Pass' if r['success'] else 'Fail'} | {str(why)[:160]} | {r['latency_s']} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--plugins-only", dest="only", default=",".join(TASKS), help="comma-separated plugin ids")
    parser.add_argument("--plugins", default=str(HERE.parent / "task0_plugins"), help="where the plugins are cloned")
    parser.add_argument("--out", default=str(HERE / "results" / "task0_gemini"))
    parser.add_argument("--pause", type=float, default=20.0, help="seconds between runs, to stay under the free tier's rate limit")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--table", action="store_true", help="only print the tables from results.jsonl")
    args = parser.parse_args()

    out = Path(args.out)
    table = out / "results.jsonl"
    rows = [json.loads(line) for line in table.read_text().splitlines()] if table.exists() else []
    if args.table:
        tables(rows)
        return
    if not os.environ.get(KEY_ENV):
        sys.exit(f"set {KEY_ENV} first: read -s \"{KEY_ENV}?Gemini key: \" && export {KEY_ENV}")
    if args.list_models:
        list_models()
        return

    plugins = Path(args.plugins).expanduser().resolve()
    clone(plugins)
    done = {(r["plugin"], r["model"], r["trial"]) for r in rows}
    out.mkdir(parents=True, exist_ok=True)
    for trial in range(1, args.trials + 1):
        for plugin in args.only.split(","):
            if (plugin, args.model, trial) in done:
                continue
            task_id, arguments = TASKS[plugin]
            home = out / plugin / args.model.replace("/", "_") / f"trial{trial}"
            if home.exists():  # a run stopped midway: set it aside
                home.rename(home.with_name(f"{home.name}-stopped-{int(time.time())}"))
            home.mkdir(parents=True)
            print(f"{plugin} · {args.model} · trial {trial}", flush=True)
            row = {**run_one(plugins / plugin, task_id, arguments, args.model, home), "trial": trial}
            with table.open("a") as sink:
                sink.write(json.dumps(row) + "\n")
            rows.append(row)
            print(f"  -> {'PASS' if row['success'] else 'FAIL'} · {row['latency_s']} s · in {row['input_tokens']:,} "
                  f"(cached {row['cached_tokens']:,}) · out {row['output_tokens']:,} · {row['model_calls']} calls", flush=True)
            time.sleep(args.pause)
    tables(rows)


if __name__ == "__main__":
    main()
