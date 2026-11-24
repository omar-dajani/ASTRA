"""The baseline-vs-stop-vs-MinHash experiment on RUSH, with NanoAgent's own run step (examples/uploaded_benchmark/step2_submit_run).

For each plugin it publishes one benchmark (publish.py: the plugin's 3 cases in harness_eval/cases/, the server's pinned model),
then, once per trial, runs it with every harness. Our harnesses are `rush astra --variant <v>`: this fork's NanoAgent, installed
once in a RUSH Lab Terminal session (see the README). The plugin's verifier judges each case. A trial whose folder already holds
runs.json is skipped, so the script resumes.

    cd ~/Documents/final-project/nanoagent/nanoagent
    eval "$(uv run python ../../harness_eval/rush_env.py)"
    uv run python ../../harness_eval/experiment.py --plugins retrieval-metrics-auditor --trials 1     # the pilot
    uv run python ../../harness_eval/experiment.py --trials 3                                        # everything
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGINS = ("mbpp-verified-solver", "mbpp-concept-tagger", "prompt-context-packer", "retrieval-metrics-auditor", "llm-trace-auditor")
RETRIES, WAIT_S = 5, 60
HARNESSES = ("rush astra --variant base", "rush astra --variant stop", "rush astra --variant minhash")


def config_file(template: Path, path: Path, values: dict[str, str]) -> Path:
    """step2's example config with our values in place of its own (top-level keys only)."""
    text = template.read_text()
    for key, value in values.items():
        text, n = re.subn(rf"^{key}:.*$", f"{key}: {value}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"{template} has no top-level `{key}:`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harnesses", default=",".join(HARNESSES), help="comma-separated; RUSH's own `nanoagent` works too")
    parser.add_argument("--plugins", default=",".join(PLUGINS))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--nanoagent", default=".", help="the nanoagent/ folder of the checkout (default: here)")
    parser.add_argument("--out", default=str(HERE / "results" / "runs"))
    parser.add_argument("--name", default="astra", help="the benchmarks' name")
    args = parser.parse_args()
    nanoagent, out = Path(args.nanoagent).resolve(), Path(args.out).resolve()
    examples = nanoagent / "examples" / "uploaded_benchmark"
    harnesses = [h.strip() for h in args.harnesses.split(",") if h.strip()]

    for trial in range(1, args.trials + 1):  # trials outermost: a partial batch still covers every plugin and harness
        for plugin in args.plugins.split(","):
            published = out / plugin / "benchmark"
            if not (published / "benchmark.json").exists():
                # publish.py, not step1_publish_benchmark: that step's macOS sandbox stops uv from fetching git dependencies.
                command = [sys.executable, str(HERE / "publish.py"), "--plugin", plugin, "--name", args.name, "--out", str(published)]
                print("$ " + " ".join(command[1:]), flush=True)
                subprocess.run(command, cwd=nanoagent, check=True)
            version = json.loads((published / "benchmark.json").read_text())["plugin_version"]
            home = out / plugin / f"trial{trial}"
            if (home / "runs.json").exists():
                continue
            if home.exists():  # an interrupted earlier try: its runs are on RUSH and the same key returns them
                home.rename(home.with_name(f"{home.name}-failed-{int(time.time())}"))
            # step2 writes only its own outputs into its folder, so its config lives beside it, not in it.
            config = config_file(examples / "configs" / "step2_submit_run.yaml", out / plugin / "configs" / f"trial{trial}.yaml", {
                "plugin": plugin, "plugin_version": version, "benchmark": args.name,
                "harnesses": json.dumps(harnesses), "idempotency_key": f"{args.name}-{plugin}-t{trial}", "follow": "true",
            })
            command = [sys.executable, str(examples / "step2_submit_run.py"), f"config={config}", f"home={home}"]
            for attempt in range(1, RETRIES + 1):
                print("$ " + " ".join(command[1:]), flush=True)
                if subprocess.run(command, cwd=nanoagent).returncode == 0:
                    break
                # Usually a dropped connection while following. The same idempotency key returns the same runs, so a retry
                # never queues them twice; the failed attempt's folder is set aside (step2 wants an empty one).
                if home.exists():
                    home.rename(home.with_name(f"{home.name}-failed-{int(time.time())}"))
                if attempt == RETRIES:
                    raise SystemExit(f"step2 failed {RETRIES} times for {plugin} trial {trial}; run the same command again to resume")
                print(f"step2 failed; retrying in {WAIT_S} s ({attempt}/{RETRIES})", flush=True)
                time.sleep(WAIT_S)


if __name__ == "__main__":
    main()
