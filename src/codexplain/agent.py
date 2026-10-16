"""The code-explanation agent, built on LangChain.

Two execution modes:

``chain`` (default, used for evaluation)
    A deterministic LCEL pipeline::

        retrieve (LSH / full-scan / none)  ->  ChatPromptTemplate  ->  LLM  ->  str

    Retrieval always runs exactly once, so every system sees the same
    workflow and differences in tokens/latency come from retrieval alone.

``tool``  (agentic)
    The LLM is given a ``search_similar_examples`` tool (backed by the same
    retriever) and decides itself whether / how often to call it before
    answering. Falls back to ``chain`` if the model cannot call tools.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.tools import tool

from .llm import TokenCounter
from .prompts import build_prompt, format_examples, prompt_inputs, system_prompt
from .retrieval import Hit, NoRetriever, RetrievalResult, Retriever


@dataclass
class ExplanationResult:
    explanation: str
    retrieved_ids: List[str]
    retrieval_scores: List[float]
    candidates_examined: int
    prompt_tokens: int
    completion_tokens: int
    context_tokens: int          # tokens spent on retrieved examples alone
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    mode: str
    retriever: str
    tool_calls: int = 0
    error: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class CodeExplainerAgent:
    def __init__(self, llm: BaseChatModel, retriever: Optional[Retriever] = None, k: int = 3,
                 skill_level: str = "beginner", mode: str = "chain",
                 max_chars_per_example: int = 1200, token_counter: Optional[TokenCounter] = None,
                 max_tool_steps: int = 3):
        self.llm = llm
        self.retriever = retriever or NoRetriever()
        self.k, self.skill_level, self.mode = k, skill_level, mode
        self.max_chars = max_chars_per_example
        self.tokens = token_counter or TokenCounter(None)
        self.max_tool_steps = max_tool_steps
        self._prompt = build_prompt()
        self._chain = self._build_chain()

    # ------------------------------------------------------------------ chain
    def _build_chain(self):
        def _retrieve(inp: dict) -> dict:
            t0 = time.perf_counter()
            res = self.retriever.retrieve(inp["code"], self.k)
            inp = dict(inp)
            inp["retrieval"] = res
            inp["retrieval_wall_ms"] = (time.perf_counter() - t0) * 1e3
            return inp

        def _to_prompt_vars(inp: dict) -> dict:
            return prompt_inputs(inp["code"], inp["retrieval"].hits, inp.get("skill_level", self.skill_level),
                                 inp.get("question"), self.max_chars)

        # Expose the pieces so callers (and LangSmith traces) can inspect them.
        self.retrieve_step = RunnableLambda(_retrieve).with_config(run_name="lsh_retrieve")
        self.prompt_step = RunnableLambda(_to_prompt_vars) | self._prompt
        return self.retrieve_step | RunnablePassthrough.assign(
            messages=self.prompt_step
        )

    def _explain_chain(self, code: str, question: Optional[str], skill_level: str) -> ExplanationResult:
        t0 = time.perf_counter()
        state = self._chain.invoke({"code": code, "question": question, "skill_level": skill_level})
        retrieval: RetrievalResult = state["retrieval"]
        messages: List[BaseMessage] = state["messages"].to_messages()
        t1 = time.perf_counter()
        ai = self.llm.invoke(messages)
        t2 = time.perf_counter()
        text = StrOutputParser().invoke(ai)
        return self._result(text, retrieval, messages, ai, t0, t1, t2, tool_calls=0, mode="chain")

    # ------------------------------------------------------------------- tool
    def _make_tool(self, collected: List[Hit], stats: dict):
        retriever, k, max_chars = self.retriever, self.k, self.max_chars

        @tool
        def search_similar_examples(code: str) -> str:
            """Find course examples whose program structure is similar to the given Python code.
            Use this before explaining unfamiliar code to see common patterns and terminology."""
            res = retriever.retrieve(code, k)
            stats["candidates"] = stats.get("candidates", 0) + res.candidates_examined
            collected.extend(h for h in res.hits if h.example.id not in {c.example.id for c in collected})
            return format_examples(res.hits, max_chars) or "No sufficiently similar examples found."

        return search_similar_examples

    def _explain_tool(self, code: str, question: Optional[str], skill_level: str) -> ExplanationResult:
        collected: List[Hit] = []
        stats: dict = {}
        search = self._make_tool(collected, stats)
        try:
            llm_tools = self.llm.bind_tools([search])
        except (NotImplementedError, AttributeError):
            return self._explain_chain(code, question, skill_level)

        sys = system_prompt(skill_level, with_context=True) + (
            "\n\nYou can call `search_similar_examples` with the student's code to look up "
            "similar examples before answering. Call it at most once or twice.")
        human = f"## Student's code\n```python\n{code.strip()}\n```\n\n"
        if question:
            human += f"## Student's question\n{question.strip()}\n\n"
        human += "Please explain the student's code."
        messages: List[BaseMessage] = [SystemMessage(sys), HumanMessage(human)]

        t0 = time.perf_counter()
        retrieval_ms, n_calls = 0.0, 0
        ai: AIMessage = AIMessage(content="")
        for _ in range(self.max_tool_steps + 1):
            ai = llm_tools.invoke(messages)
            messages.append(ai)
            if not getattr(ai, "tool_calls", None):
                break
            for tc in ai.tool_calls:
                n_calls += 1
                r0 = time.perf_counter()
                out = search.invoke(tc["args"])
                retrieval_ms += (time.perf_counter() - r0) * 1e3
                messages.append(ToolMessage(content=out, tool_call_id=tc["id"]))
        t2 = time.perf_counter()
        fake = RetrievalResult(collected, stats.get("candidates", 0), retrieval_ms)
        res = self._result(str(ai.content), fake, messages[:-1], ai, t0, t0, t2, n_calls, "tool")
        res.retrieval_ms = retrieval_ms
        return res

    # ---------------------------------------------------------------- results
    def _result(self, text, retrieval, messages, ai, t0, t1, t2, tool_calls, mode) -> ExplanationResult:
        usage = getattr(ai, "usage_metadata", None) or {}
        prompt_tokens = self.tokens.count_messages(messages)
        completion_tokens = self.tokens.count(text) if text else usage.get("output_tokens", 0)
        ctx = format_examples(retrieval.hits, self.max_chars)
        return ExplanationResult(
            explanation=text,
            retrieved_ids=[h.example.id for h in retrieval.hits],
            retrieval_scores=[round(h.score, 4) for h in retrieval.hits],
            candidates_examined=retrieval.candidates_examined,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            context_tokens=self.tokens.count(ctx) if ctx else 0,
            retrieval_ms=retrieval.latency_ms, generation_ms=(t2 - t1) * 1e3,
            total_ms=(t2 - t0) * 1e3, mode=mode, retriever=self.retriever.name,
            tool_calls=tool_calls,
        )

    # ------------------------------------------------------------------- API
    def explain(self, code: str, question: Optional[str] = None,
                skill_level: Optional[str] = None) -> ExplanationResult:
        level = skill_level or self.skill_level
        t0 = time.perf_counter()
        try:
            if self.mode == "tool":
                return self._explain_tool(code, question, level)
            return self._explain_chain(code, question, level)
        except Exception as e:  # reliability is measured, not hidden
            return ExplanationResult(
                explanation="", retrieved_ids=[], retrieval_scores=[], candidates_examined=0,
                prompt_tokens=0, completion_tokens=0, context_tokens=0, retrieval_ms=0.0,
                generation_ms=0.0, total_ms=(time.perf_counter() - t0) * 1e3, mode=self.mode,
                retriever=self.retriever.name, error=f"{type(e).__name__}: {e}")

    def as_runnable(self):
        """LangChain Runnable: {'code', 'question'?, 'skill_level'?} -> explanation str."""
        return RunnableLambda(lambda d: self.explain(d["code"], d.get("question"), d.get("skill_level")).explanation)
