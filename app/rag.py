from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: dict[str, str]


class TfidfRAGIndex:
    """Small local RAG index for resumes, projects, notes, and job descriptions."""

    def __init__(self) -> None:
        self._chunks: list[tuple[str, str, dict[str, str]]] = []
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._matrix = None

    def add_document(self, doc_id: str, text: str, metadata: dict[str, str] | None = None) -> None:
        metadata = metadata or {}
        for idx, chunk in enumerate(chunk_text(text)):
            self._chunks.append((f"{doc_id}:{idx}", chunk, metadata))
        self._fit()

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self._chunks or self._matrix is None:
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                id=self._chunks[i][0],
                text=self._chunks[i][1],
                score=float(score),
                metadata=self._chunks[i][2],
            )
            for i, score in ranked
            if score > 0
        ]

    def _fit(self) -> None:
        if self._chunks:
            self._matrix = self._vectorizer.fit_transform([chunk[1] for chunk in self._chunks])


def chunk_text(text: str, max_chars: int = 650, overlap: int = 100) -> list[str]:
    clean = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if len(clean) <= max_chars:
        return [clean] if clean else []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = max(0, end - overlap)
    return chunks

