"""Benchmark harness comparing direct prompting, random, full-scan and LSH retrieval.

Three experiments:

1. ``retrieval``   - no LLM; all queries. Retrieval accuracy vs. the exhaustive
                     exact-Jaccard ground truth, concept precision, candidates
                     examined, latency and memory.
2. ``explain``     - end-to-end agent runs on a sample of queries. Prompt/context
                     tokens, latency, explanation quality (automatic + optional
                     LLM judge) and reliability (errors, empty output, format,
                     consistency over repeats).
3. ``scaling``     - query latency / candidates vs. corpus size for full-scan vs.
                     LSH, using synthetic near-duplicate shingle sets.
"""

from __future__ import annotations

import json
import os
import random
import statistics as st
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .agent import CodeExplainerAgent
from .corpus import Example
from .llm import TokenCounter
from .quality import JUDGE_KEYS, automatic_metrics, consistency, judge_explanation
from .retrieval import (ExampleStore, FullScanRetriever, LSHRetriever, Retriever, make_retriever)
from .shingling import jaccard, shingle_code

NONTRIVIAL = lambda cs: set(cs) - {"functions"}  # nearly every snippet has a function


def _pct(xs: Sequence[float], q: float) -> float:
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return float(st.mean(xs)) if xs else None


def _rss_mb() -> Optional[float]:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except Exception:
        return None


def _write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def _write_csv(path: Path, rows: List[dict]) -> None:
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _md_table(rows: List[dict], floatfmt: str = "{:.3f}") -> str:
    if not rows:
        return "_no rows_"
    keys = list(rows[0].keys())
    fmt = lambda v: floatfmt.format(v) if isinstance(v, float) else ("-" if v is None else str(v))
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Retrieval-only experiment
# ---------------------------------------------------------------------------

def run_retrieval_eval(store: ExampleStore, queries: Sequence[Example], k: int = 3,
                       retrievers: Optional[Dict[str, Retriever]] = None) -> Dict:
    """Compare retrievers against the exhaustive exact-Jaccard top-k.

    ``recall@k`` counts every ground-truth neighbour; ``recall@k_above_t`` only
    counts neighbours whose Jaccard is >= the LSH threshold -- the items LSH is
    *designed* to find. Low-similarity "neighbours" are rarely useful context.
    """
    retrievers = retrievers or {
        "full_scan": FullScanRetriever(store),
        "lsh": LSHRetriever(store, rerank="minhash"),
        "lsh_exact_rerank": LSHRetriever(store, rerank="exact"),
        "random": make_retriever("random", store),
    }
    gt_retriever = FullScanRetriever(store)
    per_query, agg = [], {n: [] for n in retrievers}

    for q in queries:
        q_sh, _ = shingle_code(q.code, store.shingle_cfg)
        gt = gt_retriever.retrieve(q.code, k)
        gt_ids = {h.example.id for h in gt.hits if h.score > 0}
        gt_hi = {h.example.id for h in gt.hits if h.score >= store.lsh.threshold}
        q_concepts = NONTRIVIAL(q.concepts)
        for name, r in retrievers.items():
            tracemalloc.start()
            res = r.retrieve(q.code, k)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            ids = [h.example.id for h in res.hits]
            true_sims = [jaccard(q_sh, store.shingles[i]) for i in ids]
            concept_hits = [bool(q_concepts & NONTRIVIAL(store.examples[i].concepts)) for i in ids] if q_concepts else []
            row = {
                "query_id": q.id, "retriever": name, "k": k, "n_returned": len(ids),
                "recall_at_k": (len(set(ids) & gt_ids) / len(gt_ids)) if gt_ids else None,
                "recall_at_k_above_t": (len(set(ids) & gt_hi) / len(gt_hi)) if gt_hi else None,
                "mean_true_jaccard": _mean(true_sims),
                "top1_true_jaccard": true_sims[0] if true_sims else None,
                "gt_top1_jaccard": gt.hits[0].score if gt.hits else None,
                "concept_precision": _mean([float(c) for c in concept_hits]),
                "candidates_examined": res.candidates_examined,
                "candidate_fraction": res.candidates_examined / max(len(store), 1),
                "latency_ms": res.latency_ms,
                "peak_mem_kb": peak / 1024,
                "representation": res.representation,
            }
            per_query.append(row)
            agg[name].append(row)

    summary = []
    for name, rows in agg.items():
        lat = [r["latency_ms"] for r in rows]
        summary.append({
            "retriever": name,
            "queries": len(rows),
            "recall@k": _mean([r["recall_at_k"] for r in rows]),
            "recall@k_above_t": _mean([r["recall_at_k_above_t"] for r in rows]),
            "mean_true_jaccard": _mean([r["mean_true_jaccard"] for r in rows]),
            "top1_jaccard_ratio": _mean([(r["top1_true_jaccard"] or 0) / r["gt_top1_jaccard"]
                                         for r in rows if r["gt_top1_jaccard"]]),
            "concept_precision": _mean([r["concept_precision"] for r in rows]),
            "avg_returned": _mean([r["n_returned"] for r in rows]),
            "empty_rate": _mean([float(r["n_returned"] == 0) for r in rows]),
            "avg_candidates": _mean([r["candidates_examined"] for r in rows]),
            "candidate_fraction": _mean([r["candidate_fraction"] for r in rows]),
            "latency_p50_ms": _pct(lat, 50),
            "latency_p95_ms": _pct(lat, 95),
            "peak_mem_kb": _mean([r["peak_mem_kb"] for r in rows]),
        })
    return {"per_query": per_query, "summary": summary, "index": {
        **store.lsh.stats(), "index_size_kb": store.index_size_bytes() / 1024,
        "build_seconds": store.build_seconds, "corpus_size": len(store)}}


def run_ablation(corpus: Sequence[Example], queries: Sequence[Example], k: int = 3,
                 thresholds: Sequence[float] = (0.2, 0.3, 0.4, 0.5),
                 representations: Sequence[str] = ("ast", "token"),
                 shingle_ks: Sequence[int] = (3, 4, 5), num_perm: int = 128) -> Dict:
    """Grid over LSH threshold, code representation and shingle size."""
    from .shingling import ShingleConfig

    rows = []
    for rep in representations:
        for sk in shingle_ks:
            for t in thresholds:
                store = ExampleStore(corpus, ShingleConfig(k=sk, mode=rep), num_perm=num_perm, lsh_threshold=t)
                res = run_retrieval_eval(store, queries, k, {"lsh": LSHRetriever(store)})
                s = res["summary"][0]
                rows.append({"representation": rep, "shingle_k": sk, "threshold": t,
                             "bands": store.lsh.bands, "rows": store.lsh.rows,
                             "recall@k": s["recall@k"], "recall@k_above_t": s["recall@k_above_t"],
                             "concept_precision": s["concept_precision"], "empty_rate": s["empty_rate"],
                             "avg_returned": s["avg_returned"], "candidate_fraction": s["candidate_fraction"],
                             "latency_p50_ms": s["latency_p50_ms"]})
                print(f"ablation: {rep} k={sk} t={t} done", flush=True)
    return {"summary": rows}


# ---------------------------------------------------------------------------
# 2. End-to-end explanation experiment
# ---------------------------------------------------------------------------

def run_explain_eval(store: ExampleStore, queries: Sequence[Example], llm, systems: Sequence[str],
                     k: int = 3, skill_level: str = "beginner", judge=None, repeats: int = 1,
                     mode: str = "chain", token_counter: Optional[TokenCounter] = None,
                     min_similarity: float = 0.0, progress: bool = True) -> Dict:
    tc = token_counter or TokenCounter(None)
    agents = {s: CodeExplainerAgent(llm, make_retriever(s, store, min_similarity=min_similarity),
                                    k=k, skill_level=skill_level, mode=mode, token_counter=tc)
              for s in systems}
    rows: List[dict] = []
    total = len(queries) * len(systems)
    done = 0
    for q in queries:
        for s, agent in agents.items():
            outs = []
            rss_before = _rss_mb()
            for rep in range(repeats):
                res = agent.explain(q.code)
                outs.append(res)
            rss_after = _rss_mb()
            first = outs[0]
            retrieved_codes = [store.examples[i].code for i in first.retrieved_ids if i in store.examples]
            row = {"query_id": q.id, "system": s, "skill_level": skill_level,
                   "concepts": ",".join(q.concepts), **{k_: v for k_, v in first.to_dict().items() if k_ != "extra"}}
            row["mean_total_ms"] = _mean([o.total_ms for o in outs])
            row["error_rate"] = _mean([float(o.error is not None) for o in outs])
            row["empty_rate"] = _mean([float(o.error is None and not o.explanation.strip()) for o in outs])
            row["consistency"] = consistency([o.explanation for o in outs])
            row["rss_delta_mb"] = (rss_after - rss_before) if rss_before is not None else None
            row["rss_mb"] = rss_after
            row.update(automatic_metrics(first.explanation, q.code, retrieved_codes))
            if judge is not None and first.explanation:
                j = judge_explanation(judge, q.code, first.explanation, skill_level, q.description)
                row["judge_parsed"] = j is not None
                for key in (*JUDGE_KEYS, "judge_mean"):
                    row[key] = j.get(key) if j else None
            rows.append(row)
            done += 1
            if progress:
                print(f"[{done}/{total}] {s:<10} {q.id:<10} {first.total_ms:8.0f} ms  "
                      f"prompt={first.prompt_tokens} err={first.error is not None}", flush=True)

    summary = []
    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        lat = [r["total_ms"] for r in rs if r["error"] is None]
        item = {
            "system": s, "runs": len(rs),
            "avg_examples": _mean([len(r["retrieved_ids"]) for r in rs]),
            "avg_prompt_tokens": _mean([r["prompt_tokens"] for r in rs]),
            "avg_context_tokens": _mean([r["context_tokens"] for r in rs]),
            "avg_completion_tokens": _mean([r["completion_tokens"] for r in rs]),
            "avg_candidates": _mean([r["candidates_examined"] for r in rs]),
            "retrieval_ms": _mean([r["retrieval_ms"] for r in rs]),
            "latency_p50_ms": _pct(lat, 50), "latency_p95_ms": _pct(lat, 95),
            "error_rate": _mean([r["error_rate"] for r in rs]),
            "empty_rate": _mean([r["empty_rate"] for r in rs]),
            "format_adherence": _mean([r["format_adherence"] for r in rs]),
            "concept_coverage": _mean([r["concept_coverage"] for r in rs]),
            "identifier_grounding": _mean([r["identifier_grounding"] for r in rs]),
            "context_leakage": _mean([r["context_leakage"] for r in rs]),
            "flesch": _mean([r["flesch_reading_ease"] for r in rs]),
            "consistency": _mean([r["consistency"] for r in rs]),
            "peak_rss_mb": max([r["rss_mb"] for r in rs if r["rss_mb"] is not None], default=None),
        }
        if judge is not None:
            for key in (*JUDGE_KEYS, "judge_mean"):
                item[key] = _mean([r.get(key) for r in rs])
            item["judge_parse_rate"] = _mean([float(r.get("judge_parsed", False)) for r in rs])
        summary.append(item)
    return {"per_query": rows, "summary": summary}


# ---------------------------------------------------------------------------
# 3. Scaling experiment
# ---------------------------------------------------------------------------

def _perturb(sh: set, rng: random.Random, keep: float = 0.8, noise: int = 3) -> set:
    items = list(sh)
    kept = {s for s in items if rng.random() < keep}
    for _ in range(noise):
        kept.add(("SYN", str(rng.randrange(10**9))))
    return kept or set(items[:1])


def run_scaling_eval(base: Sequence[Example], queries: Sequence[Example],
                     sizes: Sequence[int] = (500, 1000, 2000, 5000, 10000), k: int = 3,
                     n_queries: int = 100, threshold: float = 0.3, num_perm: int = 128,
                     seed: int = 0) -> Dict:
    """Grow the corpus with synthetic near-duplicates and time both retrievers.

    Synthetic items are perturbed copies of real shingle sets (random 80% of
    shingles + a few unique noise shingles), mimicking a large course bank
    with many variants of the same exercises.
    """
    rng = random.Random(seed)
    qs = list(queries)[:n_queries]
    rows = []
    for size in sizes:
        store = ExampleStore([], num_perm=num_perm, lsh_threshold=threshold)
        base_sh = [(e, shingle_code(e.code, store.shingle_cfg)[0]) for e in base]
        t0 = time.perf_counter()
        i = 0
        while len(store) < size:
            e, sh = base_sh[i % len(base_sh)]
            sid = e.id if i < len(base_sh) else f"{e.id}#syn{i}"
            shs = sh if i < len(base_sh) else _perturb(sh, rng)
            ex = Example(id=sid, description=e.description, code=e.code, source="synthetic",
                         split=e.split, concepts=e.concepts)
            store.examples[sid], store.shingles[sid] = ex, shs
            store.lsh.insert(sid, store.hasher.signature(shs))
            i += 1
        build_s = time.perf_counter() - t0
        for name, r in (("full_scan", FullScanRetriever(store)), ("lsh", LSHRetriever(store))):
            lat, cands = [], []
            for q in qs:
                res = r.retrieve(q.code, k)
                lat.append(res.latency_ms)
                cands.append(res.candidates_examined)
            rows.append({"corpus_size": size, "retriever": name, "latency_mean_ms": _mean(lat),
                         "latency_p95_ms": _pct(lat, 95), "avg_candidates": _mean(cands),
                         "build_s": build_s, "index_kb": store.index_size_bytes() / 1024})
        print(f"scaling: size={size} done", flush=True)
    return {"summary": rows}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def save_report(out_dir: str | Path, results: Dict[str, Dict], config: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Code Explanation Agent - Evaluation Report", "",
          "## Configuration", "```json", json.dumps(config, indent=2, default=str), "```", ""]
    titles = {"retrieval": "Retrieval quality & efficiency", "explain": "End-to-end explanation",
              "scaling": "Scaling with corpus size", "ablation": "LSH ablation (threshold x representation x shingle size)"}
    for name, res in results.items():
        if "per_query" in res:
            _write_jsonl(out / f"{name}_per_query.jsonl", res["per_query"])
        _write_csv(out / f"{name}_summary.csv", res["summary"])
        md += [f"## {titles.get(name, name)}", "", _md_table(res["summary"]), ""]
        if "index" in res:
            md += ["**Index:** " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                             for k, v in res["index"].items()), ""]
    _maybe_plot(out, results)
    path = out / "report.md"
    path.write_text("\n".join(md))
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    return path


def _maybe_plot(out: Path, results: Dict[str, Dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if "scaling" in results:
        rows = results["scaling"]["summary"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for name, color in (("full_scan", "#6b7280"), ("lsh", "#2563eb")):
            rs = [r for r in rows if r["retriever"] == name]
            xs = [r["corpus_size"] for r in rs]
            axes[0].plot(xs, [r["latency_mean_ms"] for r in rs], "o-", label=name, color=color)
            axes[1].plot(xs, [r["avg_candidates"] for r in rs], "o-", label=name, color=color)
        axes[0].set(xlabel="corpus size", ylabel="mean query latency (ms)", title="Retrieval latency")
        axes[1].set(xlabel="corpus size", ylabel="items compared per query", title="Candidates examined")
        for ax in axes:
            ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(out / "scaling.png", dpi=150); plt.close(fig)
    if "explain" in results:
        rows = results["explain"]["summary"]
        names = [r["system"] for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(names, [r["avg_prompt_tokens"] or 0 for r in rows], color="#2563eb")
        axes[0].set(title="Average prompt tokens", ylabel="tokens")
        axes[1].bar(names, [r["latency_p50_ms"] or 0 for r in rows], color="#0d9488")
        axes[1].set(title="Median end-to-end latency", ylabel="ms")
        fig.tight_layout(); fig.savefig(out / "explain_tokens_latency.png", dpi=150); plt.close(fig)
