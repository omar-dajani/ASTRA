"""How much the MinHash filter would cut from each task's tool results, on fixed tool-call sequences with the plugins' REAL
outputs (no model involved). Run inside one plugin's checkout, which has its own environment:

    cd <plugin checkout> && uv run python <harness_eval>/redundancy_profile.py --nanoagent <nanoagent checkout>/nanoagent

For each sequence it prints every call's tokens as returned and as the filter would send them (pointer, diff or whole),
using the plugins' token rule (\\w+|[^\\w\\s]), and writes one JSON line per sequence to stdout's last line.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # the plugin checkout: its contract.py

from slimconfig import build_output, plain_output  # noqa: E402

from contract import TOOLS, Tool  # noqa: E402 — the plugin's own contract (cwd is the plugin checkout)
from plugin.__main__ import IMPLEMENTATIONS  # noqa: E402

SOLVER_WRONG = "def remove_Occ(s, ch):\n    return s.replace(ch, '')\n"
SOLVER_RIGHT = (
    "def remove_Occ(s, ch):\n    first = s.find(ch)\n    if first == -1:\n        return s\n    s = s[:first] + s[first + 1:]\n"
    "    last = s.rfind(ch)\n    if last == -1:\n        return s\n    return s[:last] + s[last + 1:]\n"
)

SEQUENCES = {
    "mbpp-verified-solver": {
        "fix-after-a-failing-run": [("get_problem", {"task_id": 11}), ("run_tests", {"task_id": 11, "code": SOLVER_WRONG}),
                                    ("run_tests", {"task_id": 11, "code": SOLVER_RIGHT})],
        "re-read-the-problem": [("get_problem", {"task_id": 11}), ("run_tests", {"task_id": 11, "code": SOLVER_RIGHT}),
                                ("get_problem", {"task_id": 11})],
    },
    "prompt-context-packer": {
        "greedy-then-best": [("list_candidates", {"query_id": "q02", "skill_level": "beginner"}),
                             ("render_prompt", {"query_id": "q02", "skill_level": "beginner", "example_ids": ["mbpp-878", "mbpp-695"]}),
                             ("render_prompt", {"query_id": "q02", "skill_level": "beginner", "example_ids": ["mbpp-878", "mbpp-825", "mbpp-551"]})],
        "re-list-candidates": [("list_candidates", {"query_id": "q02", "skill_level": "beginner"}),
                               ("list_candidates", {"query_id": "q02", "skill_level": "beginner"})],
    },
    "retrieval-metrics-auditor": {
        "read-then-score": [("list_runs", {"retriever": ""}), ("get_run", {"run_id": "run-02-lsh-ast-t05"}),
                            ("score_queries", {"run_id": "run-02-lsh-ast-t05"})],
        "two-runs-of-one-retriever": [("get_run", {"run_id": "run-01-lsh-ast-t03"}), ("get_run", {"run_id": "run-02-lsh-ast-t05"})],
    },
    "mbpp-concept-tagger": {
        "five-snippets": [("get_snippet", {"task_id": i}) for i in (11, 40, 173, 367, 400)],
    },
    "llm-trace-auditor": {
        "list-then-read": [("list_traces", {"contains": ""}), ("get_trace", {"trace_id": "trace-05-judge"})],
        "two-traces": [("get_trace", {"trace_id": "trace-02-retry"}), ("get_trace", {"trace_id": "trace-05-judge"})],
    },
}


def load_dedup(nanoagent: Path):
    spec = importlib.util.spec_from_file_location("dedup", nanoagent / "src" / "nanoagent" / "core" / "dedup.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["dedup"] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nanoagent", required=True)
    parser.add_argument("--plugin", required=True)
    args = parser.parse_args()
    dedup = load_dedup(Path(args.nanoagent))
    rows = []
    for name, calls in SEQUENCES[args.plugin].items():
        f = dedup.RedundancyFilter()
        with tempfile.TemporaryDirectory() as workspace:
            for i, (tool, arguments) in enumerate(calls, 1):
                given, _ = TOOLS[Tool(tool)]
                output = IMPLEMENTATIONS[Tool(tool)](build_output(arguments, given), Path(workspace))
                text = json.dumps(plain_output(output))  # what the task broker hands the agent
                sent = f.apply(f"call-{i}", tool, text)
                kind = "whole" if sent == text else ("pointer" if "Identical" in sent[:80] else "diff")
                print(f"{args.plugin:28} {name:26} {i} {tool:16} {len(dedup.TOKEN.findall(text)):6} -> "
                      f"{len(dedup.TOKEN.findall(sent)):6} tokens ({kind})")
        rows.append({"plugin": args.plugin, "sequence": name, **{k: v for k, v in f.summary().items() if k != "config"}})
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
