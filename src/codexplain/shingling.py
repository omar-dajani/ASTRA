"""Turn Python source code into sets of structural k-shingles.

The primary representation walks the Abstract Syntax Tree (AST) in
depth-first pre-order and emits one *label* per node, e.g. ``FunctionDef``,
``For``, ``Compare:Lt`` or ``Call:range``. User-chosen identifiers and
literal values are abstracted away, so two snippets that differ only in
variable names produce identical label sequences. Consecutive windows of
``k`` labels form the shingles that MinHash operates on.

If the code does not parse (common for student submissions), we fall back
to a normalised *token* sequence from the ``tokenize`` module so the agent
can still retrieve something useful.
"""

from __future__ import annotations

import ast
import builtins
import io
import keyword
import tokenize
import warnings
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Set, Tuple

Shingle = Tuple[str, ...]

_BUILTIN_NAMES = frozenset(dir(builtins))
# Common stdlib helpers whose names carry semantic meaning worth keeping.
_SEMANTIC_NAMES = _BUILTIN_NAMES | {
    "Counter", "defaultdict", "deque", "heapq", "heappush", "heappop",
    "heapify", "math", "re", "itertools", "collections", "functools",
    "reduce", "lru_cache", "bisect", "append", "pop", "extend", "insert",
    "remove", "keys", "values", "items", "get", "setdefault", "add",
    "update", "join", "split", "strip", "replace", "find", "count",
    "index", "sort", "reverse", "lower", "upper", "startswith",
    "endswith", "format", "copy", "left", "right", "children", "next",
    "val", "value", "self", "__init__", "__str__", "__repr__", "__eq__",
    "__lt__", "__len__", "__iter__", "super",
}


@dataclass(frozen=True)
class ShingleConfig:
    k: int = 4
    mode: str = "ast"          # "ast" | "token"
    include_ops: bool = True   # attach operator types (Add, Lt, ...) to labels
    include_calls: bool = True # attach builtin/semantic call names to labels


# ---------------------------------------------------------------------------
# AST label sequence
# ---------------------------------------------------------------------------

def _label(node: ast.AST, cfg: ShingleConfig) -> str:
    name = type(node).__name__
    if cfg.include_ops:
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.AugAssign)):
            return f"{name}:{type(node.op).__name__}"
        if isinstance(node, ast.BoolOp):
            return f"{name}:{type(node.op).__name__}"
        if isinstance(node, ast.Compare):
            return f"{name}:" + ",".join(type(o).__name__ for o in node.ops)
    if cfg.include_calls and isinstance(node, ast.Call):
        fn = node.func
        attr = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
        if attr in _SEMANTIC_NAMES:
            return f"Call:{attr}"
        return "Call"
    if isinstance(node, ast.Attribute) and node.attr in _SEMANTIC_NAMES:
        return f"Attr:{node.attr}"
    if isinstance(node, ast.Constant):
        return f"Const:{type(node.value).__name__}"
    return name


# Context nodes add noise without structure.
_SKIP = (ast.Load, ast.Store, ast.Del, ast.operator, ast.unaryop,
         ast.boolop, ast.cmpop, ast.expr_context)


def safe_parse(source: str) -> ast.Module:
    """``ast.parse`` without SyntaxWarnings (e.g. invalid escapes in old code)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def ast_labels(source: str, cfg: ShingleConfig = ShingleConfig()) -> List[str]:
    """Return the pre-order DFS label sequence of ``source``'s AST.

    Raises ``SyntaxError`` if the code cannot be parsed.
    """
    tree = safe_parse(source)
    out: List[str] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, _SKIP):
            return
        if not isinstance(node, ast.Module):
            out.append(_label(node, cfg))
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return out


# ---------------------------------------------------------------------------
# Token fallback
# ---------------------------------------------------------------------------

def token_labels(source: str) -> List[str]:
    """Normalised lexical tokens: identifiers -> ID, literals -> NUM/STR."""
    out: List[str] = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        toks = []
        # Last resort: whitespace split, still normalised.
        for t in source.split():
            out.append(t if keyword.iskeyword(t) or not t.isidentifier() else "ID")
        return out
    for tok in toks:
        if tok.type == tokenize.NAME:
            s = tok.string
            out.append(s if keyword.iskeyword(s) or s in _SEMANTIC_NAMES else "ID")
        elif tok.type == tokenize.NUMBER:
            out.append("NUM")
        elif tok.type == tokenize.STRING:
            out.append("STR")
        elif tok.type == tokenize.OP:
            out.append(tok.string)
        elif tok.type == tokenize.INDENT:
            out.append("INDENT")
        elif tok.type == tokenize.DEDENT:
            out.append("DEDENT")
    return out


# ---------------------------------------------------------------------------
# Shingles
# ---------------------------------------------------------------------------

def kshingles(labels: Sequence[str], k: int) -> Set[Shingle]:
    if not labels:
        return set()
    if len(labels) < k:
        return {tuple(labels)}
    return {tuple(labels[i:i + k]) for i in range(len(labels) - k + 1)}


def shingle_code(source: str, cfg: ShingleConfig = ShingleConfig()) -> Tuple[Set[Shingle], str]:
    """Return ``(shingles, representation_used)`` for a code snippet."""
    if cfg.mode == "ast":
        try:
            return kshingles(ast_labels(source, cfg), cfg.k), "ast"
        except (SyntaxError, ValueError, RecursionError):
            pass
    return kshingles(token_labels(source), cfg.k), "token"


def jaccard(a: Iterable, b: Iterable) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
