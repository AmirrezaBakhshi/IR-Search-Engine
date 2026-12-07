import math
from collections import Counter


class VectorSpaceModel:
    """
    Implements TF-IDF weighting and cosine-similarity retrieval.
    """

    def __init__(self, dictionary: dict[str, int], total_docs: int):
        self.dictionary = dictionary
        self.total_docs = total_docs
        self.idf: dict[str, float] = {}
        # Query vectors need IDF weights too. Initialize them immediately so
        # search() works for a freshly constructed model, not only after
        # build_doc_vectors() has been called.
        self.compute_idf()

    def compute_idf(self):
        """
        Compute smoothed inverse document frequency for every indexed term.
        """
        self.idf = {
            term: math.log((self.total_docs + 1) / (df + 1)) + 1
            for term, df in self.dictionary.items()
        }

    def build_doc_vectors(self, docs_tokens: dict[str, list[str]]) -> dict[str, dict[str, float]]:
        """Build sparse TF-IDF vectors (term -> weight) for each document."""
        self.compute_idf()
        doc_vectors = {}

        for doc_id, tokens in docs_tokens.items():
            tf_counts = Counter(tokens)
            doc_vectors[doc_id] = {
                term: tf * self.idf[term]
                for term, tf in tf_counts.items()
                if term in self.idf
            }

        return doc_vectors

    def build_query_vector(self, query_tokens: list[str]) -> dict[str, float]:
        tf_counts = Counter(query_tokens)
        return {
            term: tf * self.idf[term]
            for term, tf in tf_counts.items()
            if term in self.idf
        }

    def cosine_similarity(self, vec1: dict[str, float], vec2: dict[str, float]) -> float:
        """Calculate cosine similarity efficiently for sparse vectors."""
        if not vec1 or not vec2:
            return 0.0

        dot = sum(weight * vec2.get(term, 0.0) for term, weight in vec1.items())
        norm1 = math.sqrt(sum(weight * weight for weight in vec1.values()))
        norm2 = math.sqrt(sum(weight * weight for weight in vec2.values()))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot / (norm1 * norm2)

    def search(self, query_tokens: list[str], doc_vectors: dict[str, dict[str, float]], top_k: int = 10):
        if top_k <= 0:
            return []

        query_vector = self.build_query_vector(query_tokens)
        scores = []

        for doc_id, document_vector in doc_vectors.items():
            score = self.cosine_similarity(query_vector, document_vector)
            if score > 0:
                scores.append((doc_id, score))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
