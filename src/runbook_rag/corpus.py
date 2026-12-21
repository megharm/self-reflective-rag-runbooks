"""Load Markdown runbooks, split them into chunks, and index them in a vector store."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from .models import Chunk


def split_markdown(text: str) -> list[str]:
    """Split on blank lines but keep a heading and numbered steps together with their section."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    title = blocks[0].splitlines()[0] if blocks and blocks[0].startswith("#") else ""
    return [b if b.startswith("#") else f"{title}\n{b}" for b in blocks]


def load_runbooks(folder: str | Path) -> list[Chunk]:
    chunks = []
    for p in sorted(Path(folder).glob("*.md")):
        chunks += [Chunk(text=t, source=p.name) for t in split_markdown(p.read_text())]
    return chunks


class Index:
    def __init__(self, chunks: list[Chunk], embeddings: Embeddings):
        self.store = InMemoryVectorStore(embeddings)
        self.store.add_documents([Document(page_content=c.text, metadata={"source": c.source}) for c in chunks])

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return [Chunk(text=d.page_content, source=d.metadata["source"]) for d in self.store.similarity_search(query, k=k)]
