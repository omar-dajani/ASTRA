"""MinHash signatures, implemented from scratch with NumPy.

Each shingle is hashed to a 32-bit integer, then passed through ``num_perm``
universal hash functions ``h_i(x) = (a_i * x + b_i) mod p``. The signature
is the element-wise minimum over all shingles. The probability that two
signatures agree at any position equals the Jaccard similarity of the
underlying shingle sets, so ``mean(sig_a == sig_b)`` is an unbiased
estimate of Jaccard similarity.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

_MERSENNE_PRIME = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)


def _hash_shingle(sh) -> int:
    data = "\x1f".join(sh).encode() if isinstance(sh, tuple) else str(sh).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=4).digest(), "little")


class MinHasher:
    """Factory for MinHash signatures sharing one set of permutations."""

    def __init__(self, num_perm: int = 128, seed: int = 1):
        if num_perm <= 0:
            raise ValueError("num_perm must be positive")
        self.num_perm = num_perm
        self.seed = seed
        rng = np.random.RandomState(seed)
        self._a = rng.randint(1, int(_MERSENNE_PRIME), size=num_perm, dtype=np.uint64)
        self._b = rng.randint(0, int(_MERSENNE_PRIME), size=num_perm, dtype=np.uint64)

    def signature(self, shingles: Iterable) -> np.ndarray:
        hv = np.fromiter((_hash_shingle(s) for s in shingles), dtype=np.uint64)
        if hv.size == 0:
            return np.full(self.num_perm, _MAX_HASH, dtype=np.uint64)
        # (num_shingles, num_perm) matrix of permuted hashes.
        phv = (np.outer(hv, self._a) + self._b) % _MERSENNE_PRIME
        phv &= _MAX_HASH
        return phv.min(axis=0).astype(np.uint64)

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        if sig_a.shape != sig_b.shape:
            raise ValueError("signatures have different lengths")
        return float(np.mean(sig_a == sig_b))
