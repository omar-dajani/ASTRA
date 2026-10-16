"""Heuristic concept tagging from the AST.

Tags are used (a) to give the LLM a hint about what the code exercises and
(b) as weak relevance labels for retrieval evaluation (does a retrieved
example share a programming concept with the query?).
"""

from __future__ import annotations

import ast
from typing import Set

from .shingling import safe_parse

CONCEPTS = (
    "loops", "functions", "recursion", "arrays", "hash_tables",
    "trees", "oop", "strings", "sorting", "math",
)

_HASH_CALLS = {"dict", "set", "Counter", "defaultdict", "frozenset", "OrderedDict"}
_SORT_CALLS = {"sorted", "sort", "heapq", "heappush", "heappop", "heapify", "bisect", "nlargest", "nsmallest"}
_TREE_ATTRS = {"left", "right", "children", "parent", "root"}
_STR_CALLS = {"str", "join", "split", "strip", "replace", "lower", "upper", "startswith",
              "endswith", "find", "isdigit", "isalpha", "format", "ord", "chr"}
_MATH_CALLS = {"sqrt", "pow", "factorial", "gcd", "log", "floor", "ceil", "abs", "sum", "pi"}


def _call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def tag_concepts(source: str) -> Set[str]:
    try:
        tree = safe_parse(source)
    except (SyntaxError, ValueError):
        return set()
    tags: Set[str] = set()
    func_names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While, ast.comprehension)):
            tags.add("loops")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            tags.add("functions")
            if not isinstance(node, ast.Lambda):
                func_names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            tags.add("oop")
            if node.name.lower() in {"node", "treenode", "tree", "bst", "binarytree"}:
                tags.add("trees")
        elif isinstance(node, (ast.List, ast.ListComp, ast.Subscript, ast.Slice, ast.Tuple)):
            tags.add("arrays")
        elif isinstance(node, (ast.Dict, ast.DictComp, ast.Set, ast.SetComp)):
            tags.add("hash_tables")
        elif isinstance(node, ast.Attribute) and node.attr in _TREE_ATTRS:
            tags.add("trees")
        elif isinstance(node, ast.JoinedStr):
            tags.add("strings")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Pow, ast.FloorDiv)):
            tags.add("math")
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in _HASH_CALLS:
                tags.add("hash_tables")
            if name in _SORT_CALLS:
                tags.add("sorting")
            if name in _STR_CALLS:
                tags.add("strings")
            if name in _MATH_CALLS:
                tags.add("math")
            if name in {"list", "append", "extend", "range", "len", "zip", "enumerate"}:
                tags.add("arrays")
    # Recursion: a function body calls the function's own name.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Call):
                    continue
                f = sub.func
                direct = isinstance(f, ast.Name) and f.id == node.name
                method = (isinstance(f, ast.Attribute) and f.attr == node.name
                          and isinstance(f.value, ast.Name) and f.value.id in {"self", "cls"})
                if direct or method:
                    tags.add("recursion")
                    break
    return tags
