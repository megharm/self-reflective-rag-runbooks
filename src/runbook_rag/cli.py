"""runbook-rag "Rx power dropped on a line port, what do I check?" [--runbooks data/runbooks] [--eval]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--runbooks", default=str(ROOT / "data" / "runbooks"))
    ap.add_argument("--eval", action="store_true", help="run evals/questions.json and report citation accuracy")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args(argv)
    from langchain_openai import OpenAIEmbeddings

    from .corpus import Index, load_runbooks
    from .graph import NOT_FOUND, ask
    from .llm import OpenAILLM

    llm, index = OpenAILLM(), Index(load_runbooks(a.runbooks), OpenAIEmbeddings(model="text-embedding-3-small"))
    if a.eval:
        cases = json.loads((ROOT / "evals" / "questions.json").read_text())
        ok = 0
        for c in cases:
            s = ask(c["question"], llm, index)
            hit = (s.answer == NOT_FOUND) if c["must_cite"] is None else (c["must_cite"] in s.sources and s.grounded)
            ok += hit
            print(f"{'PASS' if hit else 'FAIL'}  {c['question']}  -> sources={s.sources} grounded={s.grounded}")
        print(f"\n{ok}/{len(cases)} passed")
        return 0 if ok == len(cases) else 1
    if not a.question:
        ap.error("question is required unless --eval")
    s = ask(a.question, llm, index)
    print(s.answer)
    if a.trace:
        print("\n".join(["", "Trace:"] + s.trace))
    return 0


if __name__ == "__main__":
    sys.exit(main())
