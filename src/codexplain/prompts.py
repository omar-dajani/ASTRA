"""System prompts tailored to the student's skill level, plus context formatting."""

from __future__ import annotations

from typing import Sequence

from langchain_core.prompts import ChatPromptTemplate

from .retrieval import Hit

SKILL_LEVELS = ("beginner", "intermediate", "advanced")

_BASE = (
    "You are a patient computer science teaching assistant who explains Python code "
    "to students. Explain what the student's code does, how it works step by step, "
    "and the key programming concepts it uses. Be accurate: only describe behaviour "
    "the code actually has. If you notice a bug or edge case, point it out gently. "
    "Do not rewrite the whole program unless asked."
)

_LEVEL = {
    "beginner": (
        "The student is a BEGINNER (first programming course). Use plain language and "
        "short sentences, define every technical term the first time you use it, walk "
        "through a tiny concrete example input, and avoid jargon like 'amortized' or "
        "'idiomatic'. Keep the explanation under about 250 words."
    ),
    "intermediate": (
        "The student is INTERMEDIATE (has finished an intro course). Explain the logic "
        "and control flow, name the data structures and patterns used, and mention time "
        "complexity informally. Keep it under about 300 words."
    ),
    "advanced": (
        "The student is ADVANCED (data structures / algorithms level). Be concise and "
        "precise: give the algorithmic idea, time and space complexity in Big-O, edge "
        "cases, and possible improvements. Keep it under about 250 words."
    ),
}

_CONTEXT_RULE = (
    "You may be given SIMILAR EXAMPLES retrieved from a course example bank. Use them "
    "only as reference for common patterns and terminology; they are NOT the student's "
    "code. Never claim the student's code does something just because an example does. "
    "You may briefly point out a helpful similarity (e.g. 'this uses the same two-pointer "
    "idea as ...')."
)

_FORMAT = (
    "Format your answer with these short sections:\n"
    "**What it does** - one or two sentences.\n"
    "**How it works** - a step-by-step walkthrough.\n"
    "**Key concepts** - bullet list of the concepts involved.\n"
    "**Watch out for** - bugs, edge cases or common mistakes (write 'Nothing major' if none)."
)


def system_prompt(skill_level: str = "beginner", with_context: bool = True) -> str:
    if skill_level not in _LEVEL:
        raise ValueError(f"skill_level must be one of {SKILL_LEVELS}")
    parts = [_BASE, _LEVEL[skill_level]]
    if with_context:
        parts.append(_CONTEXT_RULE)
    parts.append(_FORMAT)
    return "\n\n".join(parts)


def format_examples(hits: Sequence[Hit], max_chars_per_example: int = 1200) -> str:
    if not hits:
        return ""
    blocks = []
    for i, h in enumerate(hits, 1):
        code = h.example.code.strip()
        if len(code) > max_chars_per_example:
            code = code[:max_chars_per_example].rstrip() + "\n# ... (truncated)"
        concepts = ", ".join(h.example.concepts) or "n/a"
        blocks.append(
            f"### Example {i} (similarity {h.score:.2f}; concepts: {concepts})\n"
            f"Task: {h.example.description.strip()}\n```python\n{code}\n```"
        )
    return "\n\n".join(blocks)


HUMAN_TEMPLATE = (
    "{context_block}"
    "## Student's code\n```python\n{code}\n```\n\n"
    "{question_block}"
    "Please explain the student's code."
)


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", "{system}"), ("human", HUMAN_TEMPLATE)])


def prompt_inputs(code: str, hits: Sequence[Hit], skill_level: str,
                  question: str | None = None, max_chars_per_example: int = 1200) -> dict:
    ctx = format_examples(hits, max_chars_per_example)
    return {
        "system": system_prompt(skill_level, with_context=bool(hits)),
        "context_block": f"## Similar examples (reference only)\n{ctx}\n\n" if ctx else "",
        "code": code.strip(),
        "question_block": f"## Student's question\n{question.strip()}\n\n" if question else "",
    }
