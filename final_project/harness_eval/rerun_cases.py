"""Rerun every benchmark case that has no verdict (an attempt RUSH Lab ended with worker_error on all of its retries).

    cd ~/Documents/final-project/nanoagent/nanoagent
    eval "$(uv run python ../../harness_eval/rush_env.py)"
    uv run python ../../harness_eval/rerun_cases.py           # asks RUSH to rerun them, and sets each trial's runs.json aside
    uv run python ../../harness_eval/experiment.py --trials 3 # follows the same runs again (same keys) and writes the new runs.json

RUSH runs the case again inside the same run, so the run keeps its id and its other cases; experiment.py then finds the
trial without runs.json, replays the same runs and waits for the new attempts. Needs RUSH_BASE_URL, RUSH_WORKSPACE_ID and
RUSH_SESSION_TOKEN (rush_env.py).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from nanoagent.uploaded.client import BenchmarkClient

HERE = Path(__file__).resolve().parent


def unscored(runs_json: Path) -> list[tuple[str, str, str]]:
    """(run id, harness, case id) of every case whose last attempt has no verdict."""
    out = []
    for run in json.loads(runs_json.read_text())["runs"]:
        last: dict[str, dict] = {}
        for attempt in run["attempts"]:
            if attempt["case_id"] not in last or attempt["attempt_no"] > last[attempt["case_id"]]["attempt_no"]:
                last[attempt["case_id"]] = attempt
        out += [(run["run_id"], run["harness"], case) for case, attempt in last.items() if attempt["verdict"] not in ("pass", "fail")]
    return out


def main() -> None:
    root = HERE / "results" / (sys.argv[1] if len(sys.argv) > 1 else "runs")
    todo = {path: unscored(path) for path in sorted(root.glob("*/trial[0-9]/runs.json"))}
    todo = {path: cases for path, cases in todo.items() if cases}
    if not todo:
        print("every case has a verdict; nothing to rerun")
        return
    with BenchmarkClient(os.environ["RUSH_BASE_URL"], os.environ["RUSH_WORKSPACE_ID"], os.environ["RUSH_SESSION_TOKEN"]) as client:
        for path, cases in todo.items():
            for run_id, harness, case in cases:
                client.rerun(run_id, case)
                print(f"rerunning {case} of run {run_id} ({harness})")
            trial = path.parent
            trial.rename(trial.with_name(f"{trial.name}-before-rerun-{int(time.time())}"))
    print("now run experiment.py again to follow the reruns and save the new results")


if __name__ == "__main__":
    main()
