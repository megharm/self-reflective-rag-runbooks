"""Self-reflective RAG as a LangGraph state machine.

retrieve -> grade each passage -> (no relevant passages) rewrite query and retry, or give up honestly
                               -> (relevant passages) generate -> check grounding -> retry or finish
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .corpus import Index
from .llm import LLM
from .models import GroundingCheck, RAGState, Relevance, Rewrite

GRADE_SYSTEM = "Decide if the passage contains information that helps answer the question. Be strict."
REWRITE_SYSTEM = ("Rewrite the question as a search query for optical network troubleshooting runbooks. "
                  "Use standard terms (Rx power, OSNR, pre-FEC BER, span loss, amplifier gain).")
ANSWER_SYSTEM = ("Answer the operator's question using only the passages. Give ordered steps. "
                 "Cite the runbook file name in brackets after each step, e.g. [low_rx_power.md]. "
                 "If the passages do not cover something, say so.")
CHECK_SYSTEM = "Check the answer against the passages: is every claim supported, and does it answer the question?"
NOT_FOUND = "I could not find this in the runbooks. Please escalate or add a runbook for it."


def build_graph(llm: LLM, index: Index, k: int = 4):
    def retrieve(s: RAGState) -> dict:
        q = s.query or s.question
        return {"query": q, "retrieved": index.search(q, k=k), "trace": s.trace + [f"retrieve: {q}"]}

    def grade(s: RAGState) -> dict:
        keep = [c for c in s.retrieved
                if llm.structured(GRADE_SYSTEM, f"Question: {s.question}\n\nPassage ({c.source}):\n{c.text}",
                                  Relevance).relevant]
        return {"relevant": keep, "trace": s.trace + [f"grade: {len(keep)}/{len(s.retrieved)} relevant"]}

    def after_grade(s: RAGState) -> str:
        if s.relevant:
            return "generate"
        return "rewrite" if s.rewrites < s.max_rewrites else "not_found"

    def rewrite(s: RAGState) -> dict:
        q = llm.structured(REWRITE_SYSTEM, f"Question: {s.question}\nPrevious query: {s.query}", Rewrite).query
        return {"query": q, "rewrites": s.rewrites + 1, "trace": s.trace + [f"rewrite: {q}"]}

    def not_found(s: RAGState) -> dict:
        return {"answer": NOT_FOUND, "grounded": True, "sources": [], "trace": s.trace + ["not found"]}

    def generate(s: RAGState) -> dict:
        ctx = "\n\n".join(f"[{c.source}]\n{c.text}" for c in s.relevant)
        ans = llm.complete(ANSWER_SYSTEM, f"Question: {s.question}\n\nPassages:\n{ctx}")
        return {"answer": ans, "generations": s.generations + 1,
                "sources": sorted({c.source for c in s.relevant}), "trace": s.trace + ["generate"]}

    def check(s: RAGState) -> dict:
        ctx = "\n\n".join(f"[{c.source}]\n{c.text}" for c in s.relevant)
        r = llm.structured(CHECK_SYSTEM, f"Question: {s.question}\n\nPassages:\n{ctx}\n\nAnswer:\n{s.answer}",
                           GroundingCheck)
        ok = r.grounded and r.answers_question
        return {"grounded": ok, "trace": s.trace + [f"check: grounded={r.grounded} answers={r.answers_question}"]}

    def after_check(s: RAGState) -> str:
        return END if s.grounded or s.generations >= s.max_generations else "generate"

    g = StateGraph(RAGState)
    for n, f in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("not_found", not_found),
                 ("generate", generate), ("check", check)]:
        g.add_node(n, f)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "not_found"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("not_found", END)
    g.add_edge("generate", "check")
    g.add_conditional_edges("check", after_check, ["generate", END])
    return g.compile()


def ask(question: str, llm: LLM, index: Index, **kw) -> RAGState:
    return RAGState(**build_graph(llm, index).invoke(RAGState(question=question, **kw)))
