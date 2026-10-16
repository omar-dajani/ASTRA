"""LLM backends (HuggingFace open models) and token counting.

Backends
--------
``hf-local``    : run an open model locally with ``transformers`` through
                  ``langchain_huggingface.HuggingFacePipeline`` + ``ChatHuggingFace``
                  (works on CPU, CUDA, or Apple Silicon MPS).
``hf-endpoint`` : call the same open model via HuggingFace Inference
                  Providers / a dedicated Inference Endpoint (needs ``HF_TOKEN``).
``offline``     : a deterministic, rule-based stand-in used for tests, CI and
                  retrieval-only experiments. It never calls a model.
"""

from __future__ import annotations

import os
import re
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


# ---------------------------------------------------------------------------
# Offline backend
# ---------------------------------------------------------------------------

class OfflineExplainer(BaseChatModel):
    """Template-based 'LLM' so the full pipeline runs without a GPU or network."""

    @property
    def _llm_type(self) -> str:
        return "offline-explainer"

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager: Optional[CallbackManagerForLLMRun] = None, **kwargs: Any) -> ChatResult:
        from .concepts import tag_concepts

        text = "\n".join(str(m.content) for m in messages)
        m = re.search(r"## Student's code\n```python\n(.*?)\n```", text, re.S)
        code = m.group(1) if m else ""
        concepts = sorted(tag_concepts(code)) or ["basic statements"]
        fns = re.findall(r"def\s+(\w+)", code)
        n_examples = len(re.findall(r"### Example \d+", text))
        body = (
            f"**What it does** - Defines {', '.join(fns) or 'a short script'} "
            f"using {', '.join(concepts)}.\n\n"
            f"**How it works** - The code runs top to bottom; see the concepts below. "
            f"({n_examples} similar example(s) were available as reference.)\n\n"
            "**Key concepts**\n" + "\n".join(f"- {c}" for c in concepts) +
            "\n\n**Watch out for** - Nothing major."
        )
        n_in, n_out = approx_token_count(text), approx_token_count(body)
        msg = AIMessage(content=body, usage_metadata={
            "input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out})
        return ChatResult(generations=[ChatGeneration(message=msg)])


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _dtype_kwarg() -> str:
    """transformers>=4.56 renamed ``torch_dtype`` to ``dtype``."""
    try:
        import transformers
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    except Exception:
        return "torch_dtype"


def make_llm(backend: str = "hf-local", model: str = DEFAULT_MODEL, max_new_tokens: int = 512,
             temperature: float = 0.0, device: Optional[int] = None,
             device_map: Optional[str] = None, **kwargs) -> BaseChatModel:
    backend = backend.lower()
    if backend == "offline":
        return OfflineExplainer()

    from langchain_huggingface import ChatHuggingFace

    if backend == "hf-local":
        from langchain_huggingface import HuggingFacePipeline

        pipeline_kwargs = {"max_new_tokens": max_new_tokens, "return_full_text": False}
        if temperature > 0:
            pipeline_kwargs.update(do_sample=True, temperature=temperature)
        else:
            pipeline_kwargs.update(do_sample=False)
        pipe = HuggingFacePipeline.from_model_id(
            model_id=model, task="text-generation", device=device, device_map=device_map,
            model_kwargs={_dtype_kwarg(): "auto", **kwargs.get("model_kwargs", {})},
            pipeline_kwargs=pipeline_kwargs,
        )
        return ChatHuggingFace(llm=pipe, model_id=model)

    if backend == "hf-endpoint":
        from langchain_huggingface import HuggingFaceEndpoint

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        endpoint = HuggingFaceEndpoint(
            repo_id=model, task="text-generation", max_new_tokens=max_new_tokens,
            temperature=max(temperature, 0.01), do_sample=temperature > 0,
            huggingfacehub_api_token=token, provider=kwargs.get("provider", "auto"),
        )
        return ChatHuggingFace(llm=endpoint, model_id=model)

    raise ValueError(f"unknown backend '{backend}' (use hf-local, hf-endpoint, offline)")


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def approx_token_count(text: str) -> int:
    """Rough count (words + punctuation) used when no tokenizer is available."""
    return len(_TOKEN_RE.findall(text))


class TokenCounter:
    """Counts tokens with the model's own HF tokenizer when possible."""

    def __init__(self, model: Optional[str] = None):
        self.tokenizer = None
        self.kind = "approx"
        if model:
            try:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(model)
                self.kind = f"hf:{model}"
            except Exception:  # offline / not installed -> approximate
                self.tokenizer = None

    def count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return approx_token_count(text)

    def count_messages(self, messages: List[BaseMessage]) -> int:
        if self.tokenizer is not None and getattr(self.tokenizer, "chat_template", None):
            role = {"system": "system", "human": "user", "ai": "assistant"}
            conv = [{"role": role.get(m.type, "user"), "content": str(m.content)} for m in messages]
            try:
                ids = self.tokenizer.apply_chat_template(conv, add_generation_prompt=True, tokenize=True)
                if hasattr(ids, "keys"):  # newer transformers return a BatchEncoding
                    ids = ids["input_ids"]
                return len(ids)
            except Exception:
                pass
        return sum(self.count(str(m.content)) for m in messages)
