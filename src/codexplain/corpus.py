"""Example corpus: MBPP problems plus a small seed set of curated examples.

MBPP ("Mostly Basic Python Problems", Austin et al. 2021) has 974 problems
split into train (374), test (500), validation (90) and prompt (10). By
default the *test* split (500 problems) is the query benchmark and all other
splits plus the seed examples form the retrieval corpus, so a query is never
retrieved against itself.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .concepts import tag_concepts

DATA_DIR = Path(__file__).parent / "data"
SEED_FILE = DATA_DIR / "seed_examples.jsonl"
MBPP_HF_ID = "google-research-datasets/mbpp"
MBPP_RAW_URL = ("https://raw.githubusercontent.com/google-research/google-research/"
                "master/mbpp/mbpp.jsonl")


def mbpp_split_for(task_id: int) -> str:
    """Official MBPP split by task id (same as the HuggingFace 'full' config)."""
    if task_id <= 10:
        return "prompt"
    if task_id <= 510:
        return "test"
    if task_id <= 600:
        return "validation"
    return "train"


@dataclass
class Example:
    id: str
    description: str
    code: str
    source: str = "mbpp"
    split: str = ""
    tests: List[str] = field(default_factory=list)
    concepts: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.concepts:
            self.concepts = sorted(tag_concepts(self.code))

    def to_dict(self) -> dict:
        return asdict(self)


def load_seed_examples(path: Path = SEED_FILE) -> List[Example]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out.append(Example(source="seed", split="seed", **d))
    return out


def load_mbpp(splits: Sequence[str] = ("train", "test", "validation", "prompt"),
              cache_file: Optional[Path] = None) -> List[Example]:
    """Load MBPP via HuggingFace ``datasets`` (cached to JSONL if requested)."""
    if cache_file and Path(cache_file).exists():
        rows = [json.loads(l) for l in open(cache_file) if l.strip()]
        return [Example(**r) for r in rows if r["split"] in splits]

    rows = _fetch_mbpp_rows()
    out: List[Example] = [
        Example(id=f"mbpp-{r['task_id']}", description=r["text"],
                code=r["code"].replace("\r\n", "\n"), source="mbpp",
                split=mbpp_split_for(int(r["task_id"])), tests=list(r["test_list"]))
        for r in rows
    ]
    if cache_file:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w") as f:
            for e in out:
                f.write(json.dumps(e.to_dict()) + "\n")
    return [e for e in out if e.split in splits]


def _fetch_mbpp_rows() -> List[dict]:
    """Try HuggingFace ``datasets`` first, then the original GitHub JSONL."""
    try:
        from datasets import load_dataset  # heavy import, keep lazy

        ds = load_dataset(MBPP_HF_ID, "full")
        return [dict(r) for split in ds for r in ds[split]]
    except Exception as hf_err:  # offline, blocked, or datasets missing
        import urllib.request

        try:
            with urllib.request.urlopen(MBPP_RAW_URL, timeout=60) as resp:
                text = resp.read().decode()
        except Exception as gh_err:
            raise RuntimeError(f"Could not download MBPP (HF: {hf_err}; GitHub: {gh_err})") from gh_err
        return [json.loads(l) for l in text.splitlines() if l.strip()]


def benchmark_split(examples: Iterable[Example], query_split: str = "test"):
    """Partition into (corpus, queries) so queries never index themselves."""
    examples = list(examples)
    queries = [e for e in examples if e.split == query_split]
    corpus = [e for e in examples if e.split != query_split]
    return corpus, queries
