"""Minimal Python-API demo.

    python examples/demo.py                      # offline backend, no model download
    python examples/demo.py --backend hf-local   # real open model (Qwen2.5-Coder-1.5B-Instruct)
"""

import argparse

from codexplain.agent import CodeExplainerAgent
from codexplain.corpus import load_mbpp, load_seed_examples
from codexplain.llm import DEFAULT_MODEL, TokenCounter, make_llm
from codexplain.retrieval import ExampleStore, LSHRetriever

STUDENT_CODE = '''
def count_vowels(word):
    total = 0
    for ch in word.lower():
        if ch in "aeiou":
            total += 1
    return total
'''

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="offline", choices=["offline", "hf-local", "hf-endpoint"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--level", default="beginner")
    args = ap.parse_args()

    examples = load_seed_examples()
    try:
        examples += load_mbpp(splits=("train", "validation", "prompt"))
    except RuntimeError as e:
        print(f"(MBPP unavailable, using seed examples only: {e})")

    store = ExampleStore(examples, lsh_threshold=0.3)
    llm = make_llm(args.backend, args.model)
    agent = CodeExplainerAgent(llm, LSHRetriever(store), k=3, skill_level=args.level,
                               token_counter=TokenCounter(None if args.backend == "offline" else args.model))
    res = agent.explain(STUDENT_CODE, question="Why do we call lower()?")

    print(res.explanation)
    print("\nretrieved:", list(zip(res.retrieved_ids, res.retrieval_scores)))
    print(f"compared {res.candidates_examined}/{len(store)} examples, "
          f"prompt={res.prompt_tokens} tokens, total={res.total_ms:.0f} ms")
