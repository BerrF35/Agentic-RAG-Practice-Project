from __future__ import annotations

import math
from collections import Counter

from .schema import Document, SearchHit
from .text import tokenize


class TfidfRetriever:
    """Small from-scratch TF-IDF retriever for one question's 10 documents."""

    def __init__(self, documents: list[Document] | tuple[Document, ...]):
        if not documents:
            raise ValueError("TfidfRetriever needs at least one document")
        self.documents = list(documents)
        self.vocabulary: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.document_vectors: list[dict[str, float]] = []
        self.document_norms: list[float] = []
        self._fit()

    def search(self, query: str) -> SearchHit:
        query_vector, query_norm = self._vectorize_query(query)
        best_index = 0
        best_score = -1.0
        for index, vector in enumerate(self.document_vectors):
            score = self._cosine(vector, self.document_norms[index], query_vector, query_norm)
            if score > best_score:
                best_index = index
                best_score = score
        return SearchHit(
            document=self.documents[best_index],
            score=max(best_score, 0.0),
            rank=1,
        )

    def rank(self, query: str) -> list[SearchHit]:
        query_vector, query_norm = self._vectorize_query(query)
        hits: list[SearchHit] = []
        for index, vector in enumerate(self.document_vectors):
            score = self._cosine(vector, self.document_norms[index], query_vector, query_norm)
            hits.append(
                SearchHit(
                    document=self.documents[index],
                    score=max(score, 0.0),
                    rank=0,
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return [
            SearchHit(document=hit.document, score=hit.score, rank=rank)
            for rank, hit in enumerate(hits, start=1)
        ]

    def _fit(self) -> None:
        tokenized_documents = [
            tokenize(document.searchable_text) for document in self.documents
        ]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized_documents:
            document_frequency.update(set(tokens))

        self.vocabulary = {
            token: index for index, token in enumerate(sorted(document_frequency.keys()))
        }
        n_documents = len(tokenized_documents)
        self.idf = {
            token: math.log((1 + n_documents) / (1 + df)) + 1
            for token, df in document_frequency.items()
        }

        for tokens in tokenized_documents:
            vector = self._tfidf_from_tokens(tokens)
            self.document_vectors.append(vector)
            self.document_norms.append(self._norm(vector))

    def _tfidf_from_tokens(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(token for token in tokens if token in self.idf)
        total = sum(counts.values())
        if total == 0:
            return {}
        return {
            token: (count / total) * self.idf[token]
            for token, count in counts.items()
        }

    def _vectorize_query(self, query: str) -> tuple[dict[str, float], float]:
        vector = self._tfidf_from_tokens(tokenize(query))
        return vector, self._norm(vector)

    @staticmethod
    def _norm(vector: dict[str, float]) -> float:
        return math.sqrt(sum(value * value for value in vector.values()))

    @staticmethod
    def _cosine(
        left: dict[str, float],
        left_norm: float,
        right: dict[str, float],
        right_norm: float,
    ) -> float:
        if left_norm == 0 or right_norm == 0:
            return 0.0
        if len(left) > len(right):
            left, right = right, left
        dot = sum(value * right.get(token, 0.0) for token, value in left.items())
        return dot / (left_norm * right_norm)
