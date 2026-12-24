"""Word search and search by meaning, merged and then re-ranked, with small quantised ONNX models."""

import hashlib
import math
import re
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .corpus import Chunk

TOP = 5
CANDIDATES = 20  # how many merged hits the re-ranker sees
EMBEDDER = "bge-small-en-v1.5-int8"
RERANKER = "ms-marco-MiniLM-L-6-v2-int8"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TextEmbedding.add_custom_model(
    model=EMBEDDER,
    pooling=PoolingType.CLS,
    normalization=True,
    sources=ModelSource(hf="Xenova/bge-small-en-v1.5"),
    dim=384,
    model_file="onnx/model_quantized.onnx",
)
TextCrossEncoder.add_custom_model(
    model=RERANKER,
    sources=ModelSource(hf="Xenova/ms-marco-MiniLM-L-6-v2"),
    model_file="onnx/model_quantized.onnx",
)


def tokenize(text: str) -> list[str]:
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in re.findall(r"[a-z0-9]+", text.lower())]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in docs], dtype=float)
        self.norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.k1 = k1
        self.n = len(docs)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                self.postings.setdefault(term, []).append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(tokenize(query)):
            hits = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.norm[i])
        return out


class Search:
    def __init__(self, chunks: list[Chunk], cache_dir: Path, threads: int = 0):
        self.chunks = chunks
        texts = [c.indexed for c in chunks]
        options = {"cache_dir": str(cache_dir / "models"), "threads": threads or None}
        self.embedder = TextEmbedding(EMBEDDER, **options)
        self.reranker = TextCrossEncoder(RERANKER, **options)
        self.bm25 = BM25(texts)
        self.vectors, self.newly_embedded = self._piece_vectors(texts, cache_dir / "vectors.db")
        self.question_vector = lru_cache(maxsize=1000)(self._embed_question)  # in memory only

    def _piece_vectors(self, texts: list[str], file: Path) -> tuple[np.ndarray, int]:
        """Vectors are kept by content, so after an edit only the changed pieces are computed again."""
        file.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(file)
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")
        keys = [hashlib.sha256(f"{EMBEDDER}\0{t}".encode()).hexdigest() for t in texts]
        known = dict(db.execute("SELECT key, vector FROM vectors"))
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}
        for key, vector in zip(missing, self.embedder.embed(missing.values(), batch_size=16), strict=True):
            known[key] = np.asarray(vector, dtype=np.float32).tobytes()
            db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (key, known[key]))
        db.commit()
        db.close()
        return np.array([np.frombuffer(known[k], dtype=np.float32) for k in keys]), len(missing)

    def _embed_question(self, question: str) -> np.ndarray:
        return np.asarray(next(iter(self.embedder.embed([QUERY_PREFIX + question]))), dtype=np.float32)

    def __call__(self, question: str) -> list[tuple[Chunk, float]]:
        """The best pieces, best first, with the score of the re-ranker."""
        merged = np.zeros(len(self.chunks))
        for scores in (self.vectors @ self.question_vector(question), self.bm25.scores(question)):
            for rank, i in enumerate(np.argsort(-scores)[:50]):  # reciprocal rank fusion
                merged[i] += 1 / (60 + rank + 1)
        order = np.argsort(-merged)[:CANDIDATES]
        scores = self.reranker.rerank(question, [self.chunks[i].indexed for i in order])
        ranked = sorted(zip(order, scores, strict=True), key=lambda pair: -pair[1])[:TOP]
        return [(self.chunks[i], float(score)) for i, score in ranked]
