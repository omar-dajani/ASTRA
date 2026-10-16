"""Retrievers: no retrieval, random, exhaustive (full-scan) and MinHash-LSH.

All retrievers share one ``ExampleStore`` (examples + precomputed shingles +
MinHash signatures) so comparisons are apples-to-apples. Every call returns
a ``RetrievalResult`` that records how many corpus items were actually
compared, which is the key efficiency quantity LSH is meant to shrink.
"""

from __future__ import annotations

import pickle
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from .corpus import Example
from .lsh import LSHIndex
from .minhash import MinHasher
from .shingling import Shingle, ShingleConfig, jaccard, shingle_code


@dataclass
class Hit:
    example: Example
    score: float


@dataclass
class RetrievalResult:
    hits: List[Hit]
    candidates_examined: int
    latency_ms: float
    representation: str = "ast"
    extra: Dict = field(default_factory=dict)

    @property
    def examples(self) -> List[Example]:
        return [h.example for h in self.hits]


class ExampleStore:
    """Examples with cached shingles, signatures and an LSH index."""

    def __init__(self, examples: Sequence[Example], shingle_cfg: ShingleConfig = ShingleConfig(),
                 num_perm: int = 128, lsh_threshold: float = 0.3, seed: int = 1,
                 bands: Optional[int] = None, rows: Optional[int] = None):
        self.shingle_cfg = shingle_cfg
        self.hasher = MinHasher(num_perm=num_perm, seed=seed)
        self.examples: Dict[str, Example] = {}
        self.shingles: Dict[str, Set[Shingle]] = {}
        self.lsh = LSHIndex(num_perm=num_perm, threshold=lsh_threshold, bands=bands, rows=rows)
        t0 = time.perf_counter()
        for ex in examples:
            self.add(ex)
        self.build_seconds = time.perf_counter() - t0

    def add(self, ex: Example) -> None:
        sh, _ = shingle_code(ex.code, self.shingle_cfg)
        self.examples[ex.id] = ex
        self.shingles[ex.id] = sh
        self.lsh.insert(ex.id, self.hasher.signature(sh))

    def __len__(self) -> int:
        return len(self.examples)

    def encode(self, code: str):
        sh, rep = shingle_code(code, self.shingle_cfg)
        return sh, self.hasher.signature(sh), rep

    # -- persistence ---------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str | Path) -> "ExampleStore":
        with open(path, "rb") as f:
            return pickle.load(f)

    def index_size_bytes(self) -> int:
        """Approximate footprint of signatures + bucket tables."""
        sig_bytes = sum(s.nbytes for s in self.lsh._signatures.values())
        bucket_bytes = sum(len(k) + 8 * len(v) for t in self.lsh._tables for k, v in t.items())
        return sig_bytes + bucket_bytes


class Retriever:
    name = "base"

    def retrieve(self, code: str, k: int = 3) -> RetrievalResult:  # pragma: no cover
        raise NotImplementedError


class NoRetriever(Retriever):
    """Direct prompting baseline: no examples."""
    name = "direct"

    def retrieve(self, code: str, k: int = 3) -> RetrievalResult:
        return RetrievalResult(hits=[], candidates_examined=0, latency_ms=0.0, representation="none")


class RandomRetriever(Retriever):
    """Control: k random examples (shows whether *similarity* matters)."""
    name = "random"

    def __init__(self, store: ExampleStore, seed: int = 0):
        self.store, self.rng = store, random.Random(seed)

    def retrieve(self, code: str, k: int = 3) -> RetrievalResult:
        t0 = time.perf_counter()
        ids = self.rng.sample(list(self.store.examples), min(k, len(self.store)))
        hits = [Hit(self.store.examples[i], 0.0) for i in ids]
        return RetrievalResult(hits, len(ids), (time.perf_counter() - t0) * 1e3, "none")


class FullScanRetriever(Retriever):
    """Exhaustive baseline: exact Jaccard against *every* example."""
    name = "full_scan"

    def __init__(self, store: ExampleStore, min_similarity: float = 0.0):
        self.store, self.min_similarity = store, min_similarity

    def retrieve(self, code: str, k: int = 3) -> RetrievalResult:
        t0 = time.perf_counter()
        sh, rep = shingle_code(code, self.store.shingle_cfg)
        scored = [(jaccard(sh, s), eid) for eid, s in self.store.shingles.items()]
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits = [Hit(self.store.examples[eid], sc) for sc, eid in scored[:k] if sc >= self.min_similarity]
        return RetrievalResult(hits, len(scored), (time.perf_counter() - t0) * 1e3, rep)


class LSHRetriever(Retriever):
    """MinHash-LSH: only compare against examples sharing a bucket.

    Candidates are re-ranked by MinHash-estimated Jaccard (``rerank="minhash"``)
    or by exact Jaccard on the small candidate set (``rerank="exact"``).
    If LSH finds fewer than ``k`` candidates we return what we have rather
    than silently falling back to a full scan -- an empty result is a
    meaningful signal that nothing similar exists (and saves tokens).
    """
    name = "lsh"

    def __init__(self, store: ExampleStore, min_similarity: float = 0.0, rerank: str = "minhash"):
        if rerank not in {"minhash", "exact"}:
            raise ValueError("rerank must be 'minhash' or 'exact'")
        self.store, self.min_similarity, self.rerank = store, min_similarity, rerank

    def retrieve(self, code: str, k: int = 3) -> RetrievalResult:
        t0 = time.perf_counter()
        sh, sig, rep = self.store.encode(code)
        cands = self.store.lsh.candidates(sig)
        if self.rerank == "exact":
            scored = [(jaccard(sh, self.store.shingles[c]), c) for c in cands]
        else:
            scored = [(MinHasher.estimate_jaccard(sig, self.store.lsh.signature(c)), c) for c in cands]
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits = [Hit(self.store.examples[c], sc) for sc, c in scored[:k] if sc >= self.min_similarity]
        return RetrievalResult(hits, len(cands), (time.perf_counter() - t0) * 1e3, rep)


def make_retriever(name: str, store: Optional[ExampleStore], **kw) -> Retriever:
    name = name.lower()
    if name in {"direct", "none"}:
        return NoRetriever()
    if store is None:
        raise ValueError(f"retriever '{name}' needs an ExampleStore")
    if name == "random":
        return RandomRetriever(store, seed=kw.get("seed", 0))
    if name in {"full", "full_scan", "exhaustive"}:
        return FullScanRetriever(store, min_similarity=kw.get("min_similarity", 0.0))
    if name == "lsh":
        return LSHRetriever(store, min_similarity=kw.get("min_similarity", 0.0),
                            rerank=kw.get("rerank", "minhash"))
    raise ValueError(f"unknown retriever '{name}'")
