"""Tiny bag-of-words embedding so retrieval in tests is meaningful and offline."""
import hashlib
import re

from langchain_core.embeddings import Embeddings


class BagOfWordsEmbeddings(Embeddings):
    def __init__(self, size: int = 256):
        self.size = size

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.size
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.size] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)
