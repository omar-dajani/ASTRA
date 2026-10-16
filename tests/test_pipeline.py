import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from codexplain.agent import CodeExplainerAgent
from codexplain.concepts import tag_concepts
from codexplain.corpus import Example, load_seed_examples, mbpp_split_for
from codexplain.llm import OfflineExplainer, TokenCounter
from codexplain.lsh import LSHIndex, collision_probability, optimal_bands
from codexplain.minhash import MinHasher
from codexplain.quality import automatic_metrics, consistency, context_leakage, parse_judge
from codexplain.retrieval import ExampleStore, FullScanRetriever, LSHRetriever, make_retriever
from codexplain.shingling import ShingleConfig, ast_labels, jaccard, shingle_code

SUM_A = "def total(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\n"
SUM_B = "def add_all(numbers):\n    acc = 0\n    for n in numbers:\n        acc += n\n    return acc\n"
FACT = "def fact(n):\n    if n <= 1:\n        return 1\n    return n * fact(n - 1)\n"


@pytest.fixture(scope="module")
def store():
    return ExampleStore(load_seed_examples())


# --- shingling ---------------------------------------------------------------

def test_ast_shingles_ignore_identifier_names():
    a, rep_a = shingle_code(SUM_A)
    b, rep_b = shingle_code(SUM_B)
    assert rep_a == rep_b == "ast"
    assert a == b  # renamed variables -> identical structure


def test_ast_labels_capture_structure():
    labels = ast_labels(FACT)
    assert labels[0] == "FunctionDef"
    assert "If" in labels and "Compare:LtE" in labels and "BinOp:Mult" in labels


def test_syntax_error_falls_back_to_tokens():
    sh, rep = shingle_code("def broken(:\n  return 1")
    assert rep == "token" and sh


def test_token_mode():
    sh, rep = shingle_code(SUM_A, ShingleConfig(mode="token"))
    assert rep == "token" and len(sh) > 0


# --- minhash / lsh -------------------------------------------------------------

def test_minhash_estimates_jaccard():
    rng = np.random.RandomState(0)
    base = {("t", str(i)) for i in range(400)}
    other = {s for s in base if rng.rand() < 0.6} | {("u", str(i)) for i in range(50)}
    h = MinHasher(num_perm=256)
    est = MinHasher.estimate_jaccard(h.signature(base), h.signature(other))
    assert abs(est - jaccard(base, other)) < 0.08


def test_minhash_identical_and_empty():
    h = MinHasher(64)
    s = {("a",), ("b",)}
    assert MinHasher.estimate_jaccard(h.signature(s), h.signature(set(s))) == 1.0
    assert h.signature(set()).shape == (64,)


def test_optimal_bands_tracks_threshold():
    b, r = optimal_bands(0.5, 128)
    assert b * r <= 128
    assert collision_probability(0.8, b, r) > 0.9
    assert collision_probability(0.1, b, r) < 0.1


def test_lsh_candidates_and_duplicates():
    h = MinHasher(128)
    idx = LSHIndex(128, threshold=0.5)
    s1 = {("x", str(i)) for i in range(100)}
    idx.insert("a", h.signature(s1))
    idx.insert("b", h.signature({("y", str(i)) for i in range(100)}))
    assert "a" in idx.candidates(h.signature(s1))
    assert "b" not in idx.candidates(h.signature(s1))
    with pytest.raises(KeyError):
        idx.insert("a", h.signature(s1))


# --- retrieval ---------------------------------------------------------------

def test_lsh_finds_structural_twin(store):
    query = ("def find(a, t):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:\n"
             "        m = (lo + hi) // 2\n        if a[m] == t:\n            return m\n"
             "        elif a[m] < t:\n            lo = m + 1\n        else:\n            hi = m - 1\n    return -1\n")
    res = LSHRetriever(store).retrieve(query, k=3)
    assert res.hits and res.hits[0].example.id == "seed-binary-search"
    assert res.candidates_examined < len(store)
    full = FullScanRetriever(store).retrieve(query, k=3)
    assert full.candidates_examined == len(store)
    assert full.hits[0].example.id == "seed-binary-search"


def test_make_retriever_names(store):
    for n in ("direct", "random", "full_scan", "lsh"):
        assert make_retriever(n, store).retrieve(SUM_A, 2) is not None
    with pytest.raises(ValueError):
        make_retriever("nope", store)


def test_store_roundtrip(tmp_path, store):
    p = tmp_path / "idx.pkl"
    store.save(p)
    again = ExampleStore.load(p)
    assert len(again) == len(store)


# --- concepts / corpus ---------------------------------------------------------

def test_concepts():
    assert "recursion" in tag_concepts(FACT)
    assert "loops" in tag_concepts(SUM_A)
    assert {"oop", "trees"} <= tag_concepts("class TreeNode:\n    def __init__(self):\n        self.left = None\n")
    assert "hash_tables" in tag_concepts("d = {}\nd['a'] = 1\n")
    # method calling a *different* object's method of the same name is not recursion
    assert "recursion" not in tag_concepts("class S:\n    def pop(self):\n        return self.items.pop()\n")


def test_mbpp_splits():
    assert [mbpp_split_for(i) for i in (1, 11, 510, 511, 600, 601, 974)] == \
        ["prompt", "test", "test", "validation", "validation", "train", "train"]


# --- agent ---------------------------------------------------------------------

def test_chain_agent_offline(store):
    agent = CodeExplainerAgent(OfflineExplainer(), LSHRetriever(store), k=2)
    res = agent.explain(FACT, question="Why does it stop?")
    assert res.error is None and "recursion" in res.explanation
    assert res.prompt_tokens > res.context_tokens >= 0
    direct = CodeExplainerAgent(OfflineExplainer(), make_retriever("direct", None)).explain(FACT)
    assert direct.retrieved_ids == [] and direct.context_tokens == 0
    assert direct.prompt_tokens < res.prompt_tokens or not res.retrieved_ids


def test_agent_records_errors(store):
    class Boom(OfflineExplainer):
        def _generate(self, *a, **k):
            raise RuntimeError("model crashed")
    res = CodeExplainerAgent(Boom(), LSHRetriever(store)).explain(SUM_A)
    assert res.error and "model crashed" in res.error


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def test_tool_mode_calls_retriever(store):
    msgs = iter([
        AIMessage(content="", tool_calls=[{"name": "search_similar_examples", "args": {"code": FACT}, "id": "c1"}]),
        AIMessage(content="**What it does** computes a factorial with recursion."),
    ])
    agent = CodeExplainerAgent(ToolFake(messages=msgs), LSHRetriever(store), mode="tool")
    res = agent.explain(FACT)
    assert res.error is None and res.tool_calls == 1
    assert "factorial" in res.explanation


def test_runnable_interface(store):
    r = CodeExplainerAgent(OfflineExplainer(), LSHRetriever(store)).as_runnable()
    assert "What it does" in r.invoke({"code": SUM_A})


# --- quality ---------------------------------------------------------------------

def test_quality_metrics():
    text = ("**What it does** total adds numbers.\n**How it works** It loops over the list.\n"
            "**Key concepts** loops, functions\n**Watch out for** Nothing major.")
    m = automatic_metrics(text, SUM_A, [FACT])
    assert m["format_adherence"] == 1.0
    assert m["identifier_grounding"] == 1.0
    assert m["context_leakage"] == 0
    assert context_leakage("this is like fact", SUM_A, [FACT]) == 1
    assert consistency(["a b c", "a b c"]) == 1.0


def test_parse_judge():
    j = parse_judge('Sure! {"correctness": 4, "clarity": 5, "level_fit": 3, "completeness": 4, "comment": "ok"}')
    assert j["judge_mean"] == 4.0
    assert parse_judge("no json") is None


def test_token_counter_fallback():
    assert TokenCounter(None).count("def f(x): return x") > 0
