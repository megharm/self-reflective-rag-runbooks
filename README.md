# Self-Reflective RAG for Optical Network Runbooks

A LangGraph agent that answers network operations questions ("Rx power dropped on a line port, what do I
check?") from troubleshooting runbooks, and checks its own work before answering:

- **Grades** every retrieved passage for relevance and drops the irrelevant ones.
- **Rewrites** the query in standard terms (Rx power, OSNR, pre-FEC BER) when nothing relevant comes back.
- **Checks grounding**: an answer is accepted only if every claim is supported by the passages and it
  actually answers the question; otherwise it regenerates, and flags the answer if it still fails.
- **Says "not found"** instead of guessing when the runbooks do not cover the question.
- **Cites** the runbook file for each step.

```mermaid
flowchart LR
    Q([question]) --> R[Retrieve] --> G{Grade passages}
    G -->|none relevant| W[Rewrite query] --> R
    G -->|still none| N([Not in runbooks])
    G -->|relevant| A[Generate cited answer] --> C{Grounded and on-topic?}
    C -->|no, retry| A
    C -->|yes or out of retries| OUT([answer + sources + grounded flag])
```

The runbooks in `data/runbooks/` are **synthetic**, written for this project. No vendor, customer or
network data is used.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export OPENAI_API_KEY=...
runbook-rag "Rx power on a line port dropped suddenly yesterday. What should I check first?" --trace
runbook-rag --eval      # evals/questions.json: right runbook cited, grounded, out-of-scope refused
```

## Tests
`pytest -q` runs offline: a scripted LLM and a bag-of-words embedding cover the happy path, the
rewrite-and-retry loop, regeneration of an ungrounded answer, and the "not found" exit.

## Why this design
In operations work a confident wrong answer is worse than "escalate". The graph makes every decision
point explicit (relevance, rewrite, grounding) and bounded (`max_rewrites`, `max_generations`), and
returns a trace so an engineer can see why the agent answered the way it did.

## Background
I learned self-reflective and adaptive RAG with LangGraph in the Great Learning Generative AI program
(2025), where the notebook used financial filings. I rebuilt it for my own domain, optical network
troubleshooting, as a tested Python package with grounding checks, honest refusal and evals.


## License
MIT
