"""Find verified examples similar to a question.

Embeddings: sentence-transformers ``all-MiniLM-L6-v2`` (384-d, runs on CPU), cosine
similarity via a FAISS inner-product index over normalized vectors. With ~50-100
examples an exact (flat) index is instant; nothing approximate is needed.

Leakage rules (see docs/decisions/0006):
* examples come only from reviewed DEV items (``scripts/export_examples.py``);
* a question never retrieves itself (leave-one-out when evaluating on dev);
* the eval runner refuses to run TEST items whose id is in the index.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    sql: str


@dataclass(frozen=True)
class Hit:
    example: Example
    score: float  # cosine similarity, -1..1


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """(n, d) float32, L2-normalized rows."""
        ...


class SentenceTransformerEmbedder:
    """Loads the model on first use (~90 MB download the first time, then cached)."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype="float32")


_MEANING = re.compile(r"\s*\(meaning: [^()]*(\([^()]*\))?[^()]*\)\s*$")


def normalize_question(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class ExampleIndex:
    def __init__(self, examples: Sequence[Example], embedder: Embedder) -> None:
        import faiss

        self.examples = list(examples)
        self.embedder = embedder
        self.ids = {e.id for e in self.examples}
        # An ambiguous example carries "(meaning: ...)"; compare without it.
        self._norm = [normalize_question(_MEANING.sub("", e.question)) for e in self.examples]
        vectors = embedder.encode([e.question for e in self.examples]) if self.examples else None
        dim = vectors.shape[1] if vectors is not None else 1
        self._index = faiss.IndexFlatIP(dim)
        if vectors is not None:
            self._index.add(vectors)

    def __len__(self) -> int:
        return len(self.examples)

    def search(
        self, question: str, k: int = 3, min_score: float = 0.3, *, original: str | None = None
    ) -> list[Hit]:
        """Top ``k`` examples above ``min_score``, never the question itself.

        ``original`` is the question as first typed: after a clarification ``question``
        has extra text, and would no longer match its own example.
        """
        if not self.examples:
            return []
        query = self.embedder.encode([question])
        scores, idx = self._index.search(query, min(len(self.examples), k + 2))
        own = {normalize_question(question), normalize_question(original or question)}
        hits = [
            Hit(self.examples[i], float(s))
            for s, i in zip(scores[0], idx[0], strict=True)
            if i >= 0 and s >= min_score and self._norm[i] not in own
        ]
        return hits[:k]


def load_examples(path: Path) -> list[Example]:
    examples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                examples.append(Example(id=d["id"], question=d["question"], sql=d["sql"]))
    return examples


def build_example_index(path: Path, embedder: Embedder | None = None) -> ExampleIndex | None:
    """The index over ``path``, or None if there are no examples or no embedding model.

    The embedding model is an optional install (``pip install -e ".[embeddings]"``).
    """
    if not path.exists():
        log.info("No examples file at %s; retrieval is off", path)
        return None
    examples = load_examples(path)
    if not examples:
        return None
    if embedder is None:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            log.warning("sentence-transformers is not installed; retrieval is off")
            return None
        embedder = SentenceTransformerEmbedder()
    return ExampleIndex(examples, embedder)
