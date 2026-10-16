"""Banded Locality-Sensitive Hashing over MinHash signatures.

A signature of length ``n = b * r`` is split into ``b`` bands of ``r`` rows.
Each band is hashed into its own bucket table. Two items become *candidates*
if they collide in at least one band, which happens with probability
``1 - (1 - s^r)^b`` for Jaccard similarity ``s`` -- an S-curve whose
threshold is roughly ``(1/b)^(1/r)``. Only candidates are compared, so a
query touches a small slice of the corpus instead of every example.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Dict, Hashable, List, Set, Tuple

import numpy as np


def _integrate(f, a: float, b: float, n: int = 200) -> float:
    xs = np.linspace(a, b, n + 1)
    ys = np.array([f(x) for x in xs])
    return float(np.trapezoid(ys, xs) if hasattr(np, "trapezoid") else np.trapz(ys, xs))


@lru_cache(maxsize=64)
def optimal_bands(threshold: float, num_perm: int,
                  fp_weight: float = 0.5, fn_weight: float = 0.5) -> Tuple[int, int]:
    """Choose (bands, rows) minimising weighted false-positive/negative area.

    Same objective as ``datasketch.lsh._optimal_param``.
    """
    best, best_err = (1, num_perm), float("inf")
    for b in range(1, num_perm + 1):
        max_r = num_perm // b
        for r in range(1, max_r + 1):
            fp = _integrate(lambda s: 1 - (1 - s ** r) ** b, 0.0, threshold)
            fn = _integrate(lambda s: 1 - (1 - (1 - s ** r) ** b), threshold, 1.0)
            err = fp_weight * fp + fn_weight * fn
            if err < best_err:
                best, best_err = (b, r), err
    return best


def collision_probability(s: float, bands: int, rows: int) -> float:
    return 1 - (1 - s ** rows) ** bands


class LSHIndex:
    def __init__(self, num_perm: int = 128, threshold: float = 0.3,
                 bands: int | None = None, rows: int | None = None):
        if bands is None or rows is None:
            bands, rows = optimal_bands(threshold, num_perm)
        if bands * rows > num_perm:
            raise ValueError("bands * rows must be <= num_perm")
        self.num_perm, self.threshold = num_perm, threshold
        self.bands, self.rows = bands, rows
        self._tables: List[Dict[bytes, List[Hashable]]] = [defaultdict(list) for _ in range(bands)]
        self._signatures: Dict[Hashable, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._signatures)

    def _band_keys(self, sig: np.ndarray):
        for i in range(self.bands):
            yield i, sig[i * self.rows:(i + 1) * self.rows].tobytes()

    def insert(self, key: Hashable, sig: np.ndarray) -> None:
        if key in self._signatures:
            raise KeyError(f"duplicate key {key!r}")
        if len(sig) != self.num_perm:
            raise ValueError("signature length does not match num_perm")
        self._signatures[key] = sig
        for i, bk in self._band_keys(sig):
            self._tables[i][bk].append(key)

    def candidates(self, sig: np.ndarray) -> Set[Hashable]:
        out: Set[Hashable] = set()
        for i, bk in self._band_keys(sig):
            out.update(self._tables[i].get(bk, ()))
        return out

    def signature(self, key: Hashable) -> np.ndarray:
        return self._signatures[key]

    def stats(self) -> dict:
        sizes = [len(v) for t in self._tables for v in t.values()]
        return {
            "items": len(self),
            "bands": self.bands,
            "rows": self.rows,
            "buckets": len(sizes),
            "mean_bucket_size": float(np.mean(sizes)) if sizes else 0.0,
            "max_bucket_size": int(max(sizes)) if sizes else 0,
            "effective_threshold": (1 / self.bands) ** (1 / self.rows),
        }
