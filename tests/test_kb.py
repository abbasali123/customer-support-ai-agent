import pytest

from support_agent.kb import HashEmbeddings, KnowledgeBase, load_sections
from tests.conftest import ROOT

KB = ROOT / "data" / "kb"


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.from_dir(KB, HashEmbeddings())


def test_sections_loaded_with_source_titles():
    passages = load_sections(KB)
    assert len(passages) >= 15
    assert {p.source for p in passages} >= {"Returns and Refunds", "Shipping and Delivery"}


@pytest.mark.parametrize(
    ("query", "section"),
    [
        ("how long does standard shipping take", "Delivery times"),
        ("how do I reset my password", "Resetting your password"),
        ("do you accept cryptocurrency", "Payment methods"),
        ("how long until my refund shows up", "Refund timing"),
    ],
)
def test_hybrid_search_finds_the_right_section(kb, query, section):
    top = kb.search(query, k=3)
    assert section in [p.section for p in top]


def test_empty_query_returns_nothing(kb):
    assert kb.search("the of and", k=3) == []


def test_empty_kb_rejected():
    with pytest.raises(ValueError):
        KnowledgeBase([], HashEmbeddings())
