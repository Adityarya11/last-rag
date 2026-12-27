import pytest

from lastrag.retrieve import RetrieverConfig


def test_reranker_requires_dense_method():
    with pytest.raises(ValueError):
        RetrieverConfig(method="bm25", reranker="bge")
    with pytest.raises(ValueError):
        RetrieverConfig(method="rrf", reranker="minilm")


def test_reranker_on_dense_is_allowed():
    assert RetrieverConfig(reranker="bge").name == "dense|section|html+bge"
