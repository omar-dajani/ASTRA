"""Explanation-quality and reliability metrics.

Automatic (no model needed)
    * format_adherence  - fraction of the 4 required sections present
    * concept_coverage  - fraction of the code's concept tags the explanation mentions
    * identifier_grounding - fraction of the code's function names mentioned
    * context_leakage   - explanation mentions function names that appear only in
                          retrieved examples, not in the student's code (a
                          hallucination signal specific to retrieval-augmented prompting)
    * flesch_reading_ease - readability (higher = easier)

LLM-as-judge (optional)
    Rubric scores 1-5 for correctness, clarity, level_fit and completeness.
"""

from __future__ import annotations

import ast
import json
import re
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .concepts import tag_concepts
from .shingling import safe_parse

SECTIONS = ("what it does", "how it works", "key concepts", "watch out for")

CONCEPT_KEYWORDS: Dict[str, Sequence[str]] = {
    "loops": ("loop", "iterat", "for ", "while"),
    "functions": ("function", "def ", "return"),
    "recursion": ("recurs", "base case", "calls itself"),
    "arrays": ("list", "array", "index", "slice", "tuple"),
    "hash_tables": ("dict", "hash", "set", "key", "counter", "lookup"),
    "trees": ("tree", "node", "left", "right", "child", "root"),
    "oop": ("class", "object", "method", "instance", "self", "attribute", "inherit"),
    "strings": ("string", "character", "text", "substring"),
    "sorting": ("sort", "order", "heap"),
    "math": ("modulo", "remainder", "divid", "square", "power", "math", "sum", "product"),
}


def _defined_names(code: str) -> set:
    try:
        tree = safe_parse(code)
    except (SyntaxError, ValueError):
        return set(re.findall(r"def\s+(\w+)", code))
    return {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))}


def format_adherence(text: str) -> float:
    low = text.lower()
    return sum(s in low for s in SECTIONS) / len(SECTIONS)


def concept_coverage(text: str, code: str) -> Optional[float]:
    gold = tag_concepts(code)
    if not gold:
        return None
    low = text.lower()
    hit = sum(any(kw in low for kw in CONCEPT_KEYWORDS[c]) for c in gold)
    return hit / len(gold)


def identifier_grounding(text: str, code: str) -> Optional[float]:
    names = _defined_names(code)
    if not names:
        return None
    return sum(n in text for n in names) / len(names)


def context_leakage(text: str, code: str, retrieved_codes: Iterable[str]) -> int:
    """Count names defined only in retrieved examples that leak into the explanation."""
    own = _defined_names(code)
    foreign = set()
    for rc in retrieved_codes:
        foreign |= _defined_names(rc)
    foreign -= own
    foreign = {n for n in foreign if len(n) > 3}  # ignore generic short names
    return sum(bool(re.search(rf"\b{re.escape(n)}\b", text)) for n in foreign)


def _syllables(word: str) -> int:
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups) - (1 if word.endswith("e") and len(groups) > 1 else 0)
    return max(n, 1)


def flesch_reading_ease(text: str) -> Optional[float]:
    prose = re.sub(r"```.*?```", " ", text, flags=re.S)
    prose = re.sub(r"`[^`]*`", " ", prose)
    words = re.findall(r"[A-Za-z]+", prose)
    sentences = max(1, len(re.findall(r"[.!?]+(\s|$)", prose)) or 1)
    if len(words) < 5:
        return None
    syl = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syl / len(words))


def word_jaccard(a: str, b: str) -> float:
    sa, sb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def consistency(texts: Sequence[str]) -> Optional[float]:
    """Mean pairwise word-Jaccard across repeated generations (1.0 = identical)."""
    if len(texts) < 2:
        return None
    pairs = list(combinations(texts, 2))
    return sum(word_jaccard(a, b) for a, b in pairs) / len(pairs)


def automatic_metrics(text: str, code: str, retrieved_codes: Sequence[str] = ()) -> dict:
    return {
        "format_adherence": format_adherence(text),
        "concept_coverage": concept_coverage(text, code),
        "identifier_grounding": identifier_grounding(text, code),
        "context_leakage": context_leakage(text, code, retrieved_codes),
        "flesch_reading_ease": flesch_reading_ease(text),
        "explanation_words": len(text.split()),
    }


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You are an expert computer science instructor grading an explanation of a Python "
    "program written for a {level} student. Score each criterion from 1 (poor) to 5 "
    "(excellent):\n"
    "- correctness: every claim about the code's behaviour is accurate\n"
    "- clarity: easy to follow, well organised\n"
    "- level_fit: vocabulary and depth suit a {level} student\n"
    "- completeness: covers what the code does, how, and key concepts\n"
    "Reply with ONLY a JSON object like "
    '{{"correctness": 4, "clarity": 5, "level_fit": 4, "completeness": 3, "comment": "..."}}'
)

JUDGE_KEYS = ("correctness", "clarity", "level_fit", "completeness")


def parse_judge(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        d = {k: int(v) for k, v in re.findall(r'"(\w+)"\s*:\s*([1-5])', m.group(0))}
    out = {}
    for k in JUDGE_KEYS:
        try:
            v = float(d[k])
        except (KeyError, TypeError, ValueError):
            return None
        out[k] = min(5.0, max(1.0, v))
    out["judge_mean"] = sum(out[k] for k in JUDGE_KEYS) / len(JUDGE_KEYS)
    return out


def judge_explanation(judge: BaseChatModel, code: str, explanation: str, level: str,
                      task_description: str = "") -> Optional[dict]:
    human = (f"Task the code solves: {task_description}\n\n" if task_description else "") + (
        f"## Code\n```python\n{code.strip()}\n```\n\n## Explanation to grade\n{explanation.strip()}")
    try:
        ai = judge.invoke([SystemMessage(JUDGE_SYSTEM.format(level=level)), HumanMessage(human)])
    except Exception:
        return None
    return parse_judge(str(ai.content))
