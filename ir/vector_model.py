import math
from collections import defaultdict, Counter

class VectorSpaceModel:
    """
    Implements TF-IDF and Cosine Similarity.
    """

    def __init__(self, dictionary: dict[str, int], total_docs: int):
        self.dictionary = dictionary
        self.total_docs = total_docs
        self.idf = {}

    def compute_idf(self):
        """
        IDF(term) = log(N / df)
        """
        for term, df in self.dictionary.items():
            self.idf[term] = math.log((self.total_docs + 1) / (df + 1)) + 1

    def build_doc_vectors(self, docs_tokens: dict[str, list[str]]) -> dict[str, dict[str, float]]:
        """
        Builds TF-IDF vector for each document.
        Stored as sparse dict: term -> weight
        """
        self.compute_idf()
        doc_vectors = {}

        for doc_id, tokens in docs_tokens.items():
            tf_counts = Counter(tokens)
            vec = {}

            for term, tf in tf_counts.items():
                if term in self.idf:
                    vec[term] = tf * self.idf[term]

            doc_vectors[doc_id] = vec

        return doc_vectors

    def build_query_vector(self, query_tokens: list[str]) -> dict[str, float]:
        tf_counts = Counter(query_tokens)
        vec = {}

        for term, tf in tf_counts.items():
            if term in self.idf:
                vec[term] = tf * self.idf[term]

        return vec

    def cosine_similarity(self, vec1: dict[str, float], vec2: dict[str, float]) -> float:
        """
        Efficient sparse cosine similarity.
        """
        if not vec1 or not vec2:
            return 0.0

        dot = 0.0
        for term, w1 in vec1.items():
            w2 = vec2.get(term)
            if w2 is not None:
                dot += w1 * w2

        norm1 = math.sqrt(sum(w * w for w in vec1.values()))
        norm2 = math.sqrt(sum(w * w for w in vec2.values()))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot / (norm1 * norm2)

    def search(self, query_tokens: list[str], doc_vectors: dict[str, dict[str, float]], top_k=10):
        q_vec = self.build_query_vector(query_tokens)
        scores = []

        for doc_id, d_vec in doc_vectors.items():
            score = self.cosine_similarity(q_vec, d_vec)
            if score > 0:
                scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
