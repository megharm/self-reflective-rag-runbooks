"""Offline tests: scripted LLM decisions, bag-of-words embeddings, real runbook files."""
from pathlib import Path

from bow_embeddings import BagOfWordsEmbeddings
from runbook_rag.corpus import Index, load_runbooks, split_markdown
from runbook_rag.graph import NOT_FOUND, ask
from runbook_rag.llm import ScriptedLLM
from runbook_rag.models import GroundingCheck, Relevance, Rewrite

ROOT = Path(__file__).parents[1]


def index():
    return Index(load_runbooks(ROOT / "data" / "runbooks"), BagOfWordsEmbeddings())


def rel(*flags):
    return [Relevance(relevant=f) for f in flags]


def test_chunks_keep_their_runbook_title():
    chunks = split_markdown((ROOT / "data/runbooks/low_rx_power.md").read_text())
    assert all(c.startswith("# Runbook: Low received optical power") for c in chunks)


def test_retrieval_finds_the_right_runbook():
    hits = index().search("Rx power low on line port span loss", k=2)
    assert hits[0].source == "low_rx_power.md"


def test_happy_path_answers_with_sources():
    llm = ScriptedLLM(objects=rel(True, False, False, False) + [GroundingCheck(grounded=True, answers_question=True)],
                      texts=["1. Compare Rx with history [low_rx_power.md]"])
    s = ask("Rx power dropped suddenly on a line port", llm, index())
    assert s.grounded and s.sources == ["low_rx_power.md"]
    assert s.trace[-1].startswith("check: grounded=True")


def test_irrelevant_context_triggers_rewrite_then_answer():
    llm = ScriptedLLM(objects=rel(False, False, False, False) + [Rewrite(query="pre-FEC BER OSNR degradation")]
                      + rel(True, False, False, False) + [GroundingCheck(grounded=True, answers_question=True)],
                      texts=["Check OSNR [high_ber.md]"])
    s = ask("errors creeping up but customers fine", llm, index())
    assert s.rewrites == 1 and s.query == "pre-FEC BER OSNR degradation"
    assert s.answer.startswith("Check OSNR")


def test_ungrounded_answer_is_regenerated_once_then_flagged():
    llm = ScriptedLLM(objects=rel(True, False, False, False)
                      + [GroundingCheck(grounded=False, answers_question=True)] * 2,
                      texts=["made-up step", "still made up"])
    s = ask("amp input loss", llm, index(), max_generations=2)
    assert s.generations == 2 and s.grounded is False


def test_out_of_scope_question_says_not_found():
    llm = ScriptedLLM(objects=rel(False, False, False, False) + [Rewrite(query="email password reset")]
                      + rel(False, False, False, False), texts=[])
    s = ask("How do I reset my email password?", llm, index(), max_rewrites=1)
    assert s.answer == NOT_FOUND and s.sources == []
