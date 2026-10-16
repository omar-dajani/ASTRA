# codexplain — Efficient Code Explanation Agent for CS Students

An open-source LLM agent that uses **AST-based k-shingles + MinHash + Locality-Sensitive Hashing (LSH)** to retrieve structurally similar Python examples, then uses an **open HuggingFace model through LangChain** to write student-friendly explanations at the right skill level.

The research question: *Does LSH-based retrieval cut context size, latency and resource use compared with full-collection retrieval, while keeping explanation quality and reliability about the same?*

```
student code ──► ast.parse ──► pre-order node labels ──► k-shingles ──► MinHash signature (128 perms)
                                                                              │
                                    LSH band tables (b bands × r rows) ◄──────┘
                                              │  only bucket-mates are compared
                                              ▼
                          top-k similar examples (re-ranked by est. Jaccard)
                                              │
         LangChain: system prompt (skill level) + examples + code ──► HF open LLM ──► explanation
```

## What's in the box

| Module | What it does |
|---|---|
| `shingling.py` | Parses code with Python's `ast` and emits a depth-first sequence of node labels (`FunctionDef`, `For`, `Compare:Lt`, `Call:range`…). Variable names and literals are dropped, so renamed code gets the same shingles. Falls back to normalized `tokenize` tokens when the code doesn't parse. |
| `minhash.py` | NumPy MinHash written from scratch (universal hashing mod 2⁶¹−1). |
| `lsh.py` | Banded LSH index. `optimal_bands()` picks (b, r) to minimize false positives and false negatives around a target Jaccard threshold. |
| `retrieval.py` | Four retrievers that share one `ExampleStore`: `direct` (none), `random`, `full_scan` (exact Jaccard against every example), `lsh`. |
| `concepts.py` | Tags concepts from the AST: loops, functions, recursion, arrays, hash_tables, trees, oop, strings, sorting, math. |
| `prompts.py` | System prompts for beginner, intermediate and advanced students, plus rules that stop the model from describing the examples instead of the student's code. |
| `llm.py` | HuggingFace backends: `hf-local` (transformers, on CPU, CUDA or Apple MPS) and `hf-endpoint` (HF Inference). Also an `offline` stand-in for tests. Counts tokens with the model's own tokenizer. |
| `agent.py` | LangChain agent. **`chain` mode:** LCEL pipeline retrieve → prompt → LLM (deterministic, used for evaluation). **`tool` mode:** the LLM gets a `search_similar_examples` tool and decides when to call it. |
| `quality.py` | Automatic quality metrics, LLM-as-judge rubric and consistency. |
| `evaluation.py` | Experiments: `retrieval`, `explain`, `scaling`, `ablation`, plus report and plots. |
| `data/seed_examples.jsonl` | 15 hand-written examples for concepts MBPP barely covers (BSTs, tree traversal, OOP and inheritance, linked lists, hash maps). |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[local,plots,dev]"      # local = transformers + torch + accelerate
pytest -q                                 # 20 tests, no model download needed
```

MBPP downloads automatically the first time (HuggingFace `datasets`, or GitHub as a fallback) and is cached at `~/.cache/codexplain/mbpp.jsonl`.

**Model:** the default is `Qwen/Qwen2.5-Coder-1.5B-Instruct`, which runs fine on an M-series Mac. Use `--model` to swap in any HF chat model, for example `Qwen/Qwen2.5-Coder-7B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` or `microsoft/Phi-3.5-mini-instruct`. On a Mac, add `--device-map mps`. For `hf-endpoint`, set `HF_TOKEN`.

## Usage

```bash
# 1. Build the index (excludes MBPP test split so benchmark queries never retrieve themselves)
codexplain build-index --out index.pkl

# 2. Explain a file
codexplain explain my_code.py --index index.pkl --level beginner
codexplain explain my_code.py --index index.pkl --retriever full_scan --json   # compare
codexplain explain my_code.py --index index.pkl --mode tool                    # agentic tool-calling
echo 'print(sum(x*x for x in range(5)))' | codexplain explain - --level advanced --index index.pkl

# 3. Python API
python examples/demo.py --backend hf-local
```

## Evaluation

```bash
# Fast, no LLM: retrieval accuracy/latency/memory on all 500 test queries + scaling + ablation
codexplain evaluate --backend offline --experiments retrieval,scaling,ablation

# Full end-to-end with a real model and an LLM judge (use a stronger judge if you can)
codexplain evaluate --experiments explain --n 100 --level beginner \
    --backend hf-local --model Qwen/Qwen2.5-Coder-1.5B-Instruct --device-map mps \
    --judge --judge-model Qwen/Qwen2.5-Coder-7B-Instruct --repeats 3
```

Each run writes `results/<timestamp>/` with `report.md`, `*_summary.csv`, `*_per_query.jsonl`, `config.json` and PNG plots.

**Setup:** queries are the 500-problem MBPP test split. The corpus is MBPP train + validation + prompt (474) plus the 15 seed examples, for 489 in total.

**Systems compared:** `direct` (no retrieval), `random` (k random examples, control), `full_scan` (exact Jaccard over the whole collection), `lsh`.

### Metrics

| Proposal metric | Measured as |
|---|---|
| Retrieval accuracy | `recall@k` against exhaustive exact-Jaccard top-k. `recall@k_above_t` only counts ground-truth neighbours above the LSH threshold (the ones LSH is designed to find). Also `concept_precision` (retrieved example shares a non-trivial concept tag) and `top1_jaccard_ratio`. |
| Explanation quality | LLM-judge 1–5 scores for correctness, clarity, level_fit and completeness, using the MBPP task text as ground truth. Automatic: `concept_coverage`, `identifier_grounding`, `format_adherence`, Flesch reading ease, and `context_leakage` (the explanation names functions that exist only in the retrieved examples, which is a retrieval-induced hallucination). |
| Token usage | Prompt, context and completion tokens, counted with the model's own tokenizer and chat template. |
| Latency | Retrieval ms, generation ms, end-to-end p50 and p95. |
| Memory / resources | `tracemalloc` peak per retrieval, process RSS, index size in KB, items compared per query. |
| Reliability | Error rate, empty-output rate, format adherence, and consistency (mean pairwise word-Jaccard over `--repeats` runs). |

### Sample results (included in `results/sample_offline/`)

These were run with the `offline` backend. Retrieval, scaling, ablation and **token** numbers are real. Explanation-quality columns are **not** meaningful until you run with a real model.

**Retrieval (500 queries, k=3, AST 4-shingles, threshold 0.3 → 37 bands × 3 rows):**

| retriever | recall@k | recall@k (≥ t) | concept precision | avg returned | items compared | p50 ms |
|---|---|---|---|---|---|---|
| full_scan | 1.000 | 1.000 | 0.854 | 3.00 | 489 (100%) | 4.31 |
| **lsh** | 0.435 | **0.852** | **0.909** | 2.00 | **5.1 (1.0%)** | **0.88** |
| random | 0.007 | 0.006 | 0.614 | 3.00 | 3 | 0.04 |

**Context cost (100 queries):** `lsh` passes 1.9 examples and about 164 context tokens on average, against 3 examples and about 255 tokens for `full_scan`. That cuts prompt size by 18% (504 vs 616 tokens).

**Scaling** (synthetic near-duplicates): full-scan latency grows linearly, from 2.6 ms at 500 items to about 93 ms at 20k. LSH stays around 1 ms and compares about 113 items at 20k (`scaling.png`).

**Ablation, AST vs token shingles (k=4, t=0.3):** AST shingles give higher concept precision (0.909 vs 0.804). Abstracting syntax helps retrieval focus on what the code means.

The trade-off: at t=0.3, LSH returns nothing for 20% of queries, because nothing in MBPP is structurally close enough. That isn't a bug: the agent falls back to answering directly and saves those tokens. Whether that hurts quality is exactly what the `explain` experiment with a real model answers. Lower `--threshold` (for example 0.2) raises recall.

## Extending

* **Bigger or other corpus:** add JSONL rows `{"id", "description", "code"}` to `data/seed_examples.jsonl`, or build a store from any list of `Example`.
* **Student skill level:** `--level beginner|intermediate|advanced`. Run `evaluate` once per level to measure level fit.
* **Agentic mode:** `--mode tool` lets the model choose to search. Compare `tool_calls` and quality against `chain`.
* **Tracing:** set `LANGCHAIN_TRACING_V2=true` to see the retrieval step and LLM call in LangSmith.

## Project layout

```
src/codexplain/  shingling.py minhash.py lsh.py retrieval.py concepts.py corpus.py
                 prompts.py llm.py agent.py quality.py evaluation.py cli.py data/
tests/           test_pipeline.py
examples/        demo.py
results/         sample_offline/
```

## References

Austin et al., 2021, *Program Synthesis with Large Language Models* (MBPP) · Broder, 1997, *On the resemblance and containment of documents* (MinHash) · Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, Ch. 3 (LSH banding).

License: MIT
