"""codexplain: efficient, retrieval-augmented code explanations for CS students."""

from .corpus import Example, load_mbpp, load_seed_examples
from .retrieval import ExampleStore, FullScanRetriever, LSHRetriever, NoRetriever, make_retriever
from .shingling import ShingleConfig, shingle_code

__all__ = [
    "Example", "load_mbpp", "load_seed_examples", "ExampleStore", "FullScanRetriever",
    "LSHRetriever", "NoRetriever", "make_retriever", "ShingleConfig", "shingle_code",
]
__version__ = "0.1.0"
