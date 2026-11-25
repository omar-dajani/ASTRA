# Final project: ending NanoAgent's run when the answer is delivered, and a MinHash filter for repeated tool output

COMP 480/580, Aneesha Nayak (an127) and Omar Dajani (od20).

We changed NanoAgent in two ways, each behind its own flag, and compared them with unchanged NanoAgent on five RUSH Lab
benchmarks (our five plugins, 3 cases each, 3 trials, DeepSeek V4 Flash):

- **Stop rule** (`NANOAGENT_STOP_AFTER`): the run ends once a tool call that delivers the answer succeeds (`submit`, or a
  write of `answer.json` holding a JSON object), instead of calling the model again for a closing message.
- **MinHash redundancy filter** (`NANOAGENT_DEDUP=1`): a tool result that repeats an earlier one is sent as a pointer, and a
  near-duplicate (Jaccard >= 0.6 on 5-token shingles, 128-permutation MinHash, LSH with 32 bands) as only what changed.

The code is in our NanoAgent fork: https://github.com/aneesha2500/nanoagent/tree/minhash-dedup
(`nanoagent/src/nanoagent/core/stop.py`, `core/dedup.py`, `cli/astra.py`, hooked into `core/agent.py`).

## Result

![Input tokens per case](results/input_tokens.png)

The stop rule cut input tokens by 15% to 66% on four of the five tasks, with pass rates within one case of the baseline.
The MinHash filter never fired: in 817 tool results no result repeated an earlier one, and the five near repeats were too
short to compress. `results/summary.csv` has every number; the report explains them.

## Install the harness in RUSH Lab

In a RUSH Lab Terminal session (the plugin page's Harness tab, or `uv run nanoagent harness plugin=<plugin> harness=shell`):

```
pip install --no-deps "https://github.com/aneesha2500/nanoagent/archive/refs/heads/minhash-dedup.tar.gz#subdirectory=nanoagent"
rush astra --help
exit
```

`astra` then shows under **Installed agent** on every benchmark page; run it as `astra --variant base|stop|minhash|both`.

## Reproduce

With RUSH Lab open and signed in, from this folder:

```
make setup        # our NanoAgent fork, installed with uv
make test         # 34 tests of the stop rule, the filter and the harness
make task0        # Task 0 (RUSH Lab's own nanoagent, results/task0/)
make experiment   # publish the benchmarks (cases/*.yaml) and run the three variants (results/runs/)
make results      # results/summary.csv and the main plot, results/input_tokens.png
```

| File | What it does |
|---|---|
| `cases/<plugin>.yaml` | The 3 cases of each benchmark: a prompt and the arguments it states |
| `publish.py` | Publishes one plugin's cases as a RUSH Lab benchmark (pins each case's answer with the plugin's reference tool) |
| `experiment.py` | Runs the benchmarks with each harness, once per trial; resumes and retries dropped connections |
| `task0.py` | Task 0: RUSH Lab's nanoagent on one request per task, with tokens, latency and failures |
| `summarize.py` | The table of section 8 (`results/summary.csv`) |
| `plot_results.py` | The report's main plot (`results/input_tokens.png`) |
| `rush_env.py` | Prints the RUSH Lab connection variables from the RUSH Lab app (the token stays in your shell) |
| `results/` | Every run's `runs.json` (tokens, latency, verdicts), the Task 0 attempts, and the summary |
