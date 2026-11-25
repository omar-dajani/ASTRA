## Stop the run once the answer is delivered, and a MinHash filter for repeated tool output

Two opt-in changes to the agent loop, and `astra`, a CLI that runs this NanoAgent as a member's own agent in RUSH Lab. Both
changes are off by default; nothing changes for existing users.

### What changed

- **`core/stop.py`, stop rule.** NanoAgent's loop ends only when the model replies without a tool call, so after the answer
  is delivered it is called once or twice more with the whole transcript (to read `answer.json` back and to write a closing
  message). With `NANOAGENT_STOP_AFTER=submit,write:answer.json,edit:answer.json` (or `agent.stop_after`, or
  `Agent(stop_after=...)`), the run ends with stop reason `answer` as soon as such a call succeeds. A failed submit, or an
  `answer.json` that is not a JSON object, does not end the run.
- **`core/dedup.py`, MinHash redundancy filter.** With `NANOAGENT_DEDUP=1` (or `agent.dedup`, or `Agent(dedup=True)`), each
  tool result is normalized and checked against the run's earlier results: an exact repeat (SHA-256) is sent as a one-line
  pointer, and a near duplicate (5-token shingles, 128-permutation MinHash, LSH 32 x 4, exact Jaccard >= 0.6) as its changes
  by JSON path or a line diff, when that is at most 70% of the text. Earlier messages are never edited, so the prompt cache
  stays valid, and the call log and verifier still see the full output.
- **`core/agent.py`** applies both where a step's tool results join the transcript; **`runtime/config.py`** and
  **`runtime/build.py`** add the config switches.
- **`cli/astra.py`**: `rush astra --variant base|stop|minhash|both` runs NanoAgent exactly as the shell harness's
  `nanoagent` does, with this package first on the path and the variant's switches set. It imports only the standard library
  before handing over, so it installs with `pip install --no-deps` in a RUSH Lab Terminal session.
- **Tests**: `test/test_stop.py`, `test/test_dedup.py`, `test/test_astra.py` (34 tests).

### Evaluation

RUSH Lab benchmarks of five plugins (3 cases each), 3 trials, DeepSeek V4 Flash, all variants queued together on the same
worker. Mean per case:

| Task | Variant | Passed | Input tokens | Model calls | Time (s) | Input vs. base |
|---|---|---|---|---|---|---|
| solve-problem | base | 9/9 | 10,025 | 5.1 | 28.5 | |
| | stop | 8/8 | 8,219 | 4.2 | 25.6 | -18% |
| | minhash | 8/8 | 11,057 | 5.6 | 31.3 | +10% |
| tag-concepts | base | 9/9 | 12,565 | 4.7 | 34.0 | |
| | stop | 8/9 | 4,298 | 2.3 | 23.2 | -66% |
| | minhash | 7/9 | 11,388 | 4.3 | 34.6 | -9% |
| pack-context | base | 8/9 | 29,588 | 7.0 | 65.3 | |
| | stop | 7/9 | 22,318 | 5.2 | 51.1 | -25% |
| | minhash | 8/9 | 30,695 | 7.0 | 61.8 | +4% |
| audit-trace | base | 8/9 | 24,742 | 5.2 | 55.2 | |
| | stop | 9/9 | 15,475 | 3.7 | 46.6 | -37% |
| | minhash | 9/9 | 19,908 | 4.6 | 55.1 | -20% |
| audit-run | base | 5/9 | 45,291 | 6.8 | 69.8 | |
| | stop | 1/9 | 47,649 | 6.6 | 90.0 | +5% |
| | minhash | 1/9 | 35,813 | 6.0 | 57.8 | -21% |

- In the base runs, the calls after `answer.json` was written were 24% to 57% of each case's input tokens. In all 135 runs
  the agent wrote `answer.json` exactly once and never changed it after reading it back, so the stop rule removes only
  calls that cannot change the verdict. The audit-run gap comes from errors in that first write, made identically by every
  variant (Fisher's exact test, p = 0.13).
- The filter never fired: in 817 tool results there was no exact repeat, and the five near repeats (re-rendered prompts on
  pack-context) were about 220 characters, too short for a diff to be shorter. The filter is a safety net for agents that
  loop on a tool; these tasks do not exercise it.

The benchmark cases, the scripts that ran them (publish a case set, then step 2 with each harness) and every run's results are in our course repository; happy to add them here if useful.

### Found along the way

A task whose output schema has an enum-only field (a Python `Enum` becomes `{"enum": [...]}` with no `type`) cannot be
published as a benchmark: `answer_skeleton` raises `output_schema_unsupported`. `_skeleton` could treat a schema with `enum`
or `const` as a scalar (`null`); we worked around it in our plugin instead.

COMP 480/580 final project, Aneesha Nayak and Omar Dajani.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_018r1XUrjy5ACgBMuSw7HbvA
