"""Command-line interface.

    codexplain build-index  --out index.pkl
    codexplain explain      my_code.py --index index.pkl --level beginner
    codexplain evaluate     --experiments retrieval,explain,scaling --n 50
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

DEFAULT_CACHE = Path.home() / ".cache" / "codexplain" / "mbpp.jsonl"


def _load_examples(args, exclude_split: str | None = None):
    from .corpus import load_mbpp, load_seed_examples

    exs = []
    if not args.no_mbpp:
        exs += load_mbpp(cache_file=Path(args.mbpp_cache))
    if not args.no_seed:
        exs += load_seed_examples()
    if exclude_split:
        exs = [e for e in exs if e.split != exclude_split]
    return exs


def _make_store(args, examples):
    from .retrieval import ExampleStore
    from .shingling import ShingleConfig

    cfg = ShingleConfig(k=args.shingle_k, mode=args.representation)
    return ExampleStore(examples, shingle_cfg=cfg, num_perm=args.num_perm,
                        lsh_threshold=args.threshold, bands=args.bands, rows=args.rows)


def _add_corpus_args(p):
    g = p.add_argument_group("corpus / index")
    g.add_argument("--no-mbpp", action="store_true", help="only use the bundled seed examples")
    g.add_argument("--no-seed", action="store_true", help="do not add bundled seed examples")
    g.add_argument("--mbpp-cache", default=str(DEFAULT_CACHE))
    g.add_argument("--representation", choices=["ast", "token"], default="ast")
    g.add_argument("--shingle-k", type=int, default=4)
    g.add_argument("--num-perm", type=int, default=128)
    g.add_argument("--threshold", type=float, default=0.3, help="LSH Jaccard threshold")
    g.add_argument("--bands", type=int, default=None)
    g.add_argument("--rows", type=int, default=None)


def _add_llm_args(p):
    from .llm import DEFAULT_MODEL

    g = p.add_argument_group("LLM")
    g.add_argument("--backend", choices=["hf-local", "hf-endpoint", "offline"], default="hf-local")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--device-map", default=None, help="e.g. 'auto' (needs accelerate), 'mps', 'cuda'")


def _llm(args):
    from .llm import make_llm
    return make_llm(args.backend, args.model, args.max_new_tokens, args.temperature,
                    device_map=args.device_map)


def _token_counter(args):
    from .llm import TokenCounter
    return TokenCounter(None if args.backend == "offline" else args.model)


# ---------------------------------------------------------------------------

def cmd_build_index(args):
    exs = _load_examples(args, exclude_split=None if args.include_test else "test")
    store = _make_store(args, exs)
    store.save(args.out)
    print(json.dumps({"saved": args.out, "examples": len(store), "build_seconds": round(store.build_seconds, 3),
                      **store.lsh.stats()}, indent=2))


def cmd_explain(args):
    from .agent import CodeExplainerAgent
    from .retrieval import ExampleStore, make_retriever

    code = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
    if args.index and Path(args.index).exists():
        store = ExampleStore.load(args.index)
    else:
        store = _make_store(args, _load_examples(args))
    agent = CodeExplainerAgent(_llm(args), make_retriever(args.retriever, store, min_similarity=args.min_similarity),
                               k=args.k, skill_level=args.level, mode=args.mode,
                               token_counter=_token_counter(args))
    res = agent.explain(code, question=args.question)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return
    if res.error:
        print(f"ERROR: {res.error}", file=sys.stderr)
        sys.exit(1)
    print(res.explanation)
    print("\n---")
    print(f"retriever={res.retriever} examples={res.retrieved_ids} scores={res.retrieval_scores}")
    print(f"candidates={res.candidates_examined}/{len(store)} prompt_tokens={res.prompt_tokens} "
          f"context_tokens={res.context_tokens} retrieval={res.retrieval_ms:.2f}ms total={res.total_ms:.0f}ms")


def cmd_evaluate(args):
    from .corpus import benchmark_split
    from .evaluation import run_ablation, run_explain_eval, run_retrieval_eval, run_scaling_eval, save_report

    all_ex = _load_examples(args)
    corpus, queries = benchmark_split(all_ex, query_split="test")
    if not queries:
        sys.exit("No MBPP test-split queries found (did you pass --no-mbpp?).")
    store = _make_store(args, corpus)
    print(f"corpus={len(corpus)} queries={len(queries)} lsh={store.lsh.stats()}", flush=True)

    exps = [e.strip() for e in args.experiments.split(",") if e.strip()]
    results, cfg = {}, {k: v for k, v in vars(args).items() if k != "func"}
    cfg["corpus_size"], cfg["query_count"] = len(corpus), len(queries)

    if "retrieval" in exps:
        results["retrieval"] = run_retrieval_eval(store, queries, k=args.k)
    if "explain" in exps:
        rng = random.Random(args.seed)
        sample = rng.sample(queries, min(args.n, len(queries)))
        judge = None
        if args.judge:
            from .llm import make_llm
            judge = make_llm(args.judge_backend or args.backend, args.judge_model or args.model,
                             max_new_tokens=200, temperature=0.0, device_map=args.device_map)
        results["explain"] = run_explain_eval(
            store, sample, _llm(args), systems=[s.strip() for s in args.systems.split(",")], k=args.k,
            skill_level=args.level, judge=judge, repeats=args.repeats, mode=args.mode,
            token_counter=_token_counter(args), min_similarity=args.min_similarity)
    if "scaling" in exps:
        sizes = [int(x) for x in args.sizes.split(",")]
        results["scaling"] = run_scaling_eval(corpus, queries, sizes=sizes, k=args.k,
                                              threshold=args.threshold, num_perm=args.num_perm)
    if "ablation" in exps:
        results["ablation"] = run_ablation(corpus, queries, k=args.k, num_perm=args.num_perm)
    out = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    path = save_report(out, results, cfg)
    print(path.read_text())
    print(f"\nResults written to {out}")


# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="codexplain", description="Efficient code-explanation agent (MinHash + LSH)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-index", help="build and save the example index")
    _add_corpus_args(b)
    b.add_argument("--out", default="index.pkl")
    b.add_argument("--include-test", action="store_true", help="also index the MBPP test split")
    b.set_defaults(func=cmd_build_index)

    e = sub.add_parser("explain", help="explain a Python file ('-' for stdin)")
    e.add_argument("file")
    _add_corpus_args(e)
    _add_llm_args(e)
    e.add_argument("--index", default=None, help="prebuilt index from build-index")
    e.add_argument("--retriever", choices=["lsh", "full_scan", "random", "direct"], default="lsh")
    e.add_argument("--k", type=int, default=3)
    e.add_argument("--min-similarity", type=float, default=0.0)
    e.add_argument("--level", choices=["beginner", "intermediate", "advanced"], default="beginner")
    e.add_argument("--mode", choices=["chain", "tool"], default="chain")
    e.add_argument("--question", default=None)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_explain)

    v = sub.add_parser("evaluate", help="run benchmark experiments on MBPP")
    _add_corpus_args(v)
    _add_llm_args(v)
    v.add_argument("--experiments", default="retrieval,explain,scaling",
                   help="comma list of: retrieval, explain, scaling, ablation")
    v.add_argument("--systems", default="direct,random,full_scan,lsh")
    v.add_argument("--n", type=int, default=50, help="queries sampled for the explain experiment")
    v.add_argument("--k", type=int, default=3)
    v.add_argument("--min-similarity", type=float, default=0.0)
    v.add_argument("--level", choices=["beginner", "intermediate", "advanced"], default="beginner")
    v.add_argument("--mode", choices=["chain", "tool"], default="chain")
    v.add_argument("--repeats", type=int, default=1, help=">1 measures output consistency")
    v.add_argument("--judge", action="store_true", help="score explanations with an LLM judge")
    v.add_argument("--judge-backend", default=None)
    v.add_argument("--judge-model", default=None)
    v.add_argument("--sizes", default="500,1000,2000,5000,10000")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--out", default="results")
    v.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
