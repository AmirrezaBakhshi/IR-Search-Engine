import json

class Evaluator:
    """
    Computes Precision@k for ranked retrieval results.
    """

    def __init__(self, relevance_path: str):
        self.relevance = self._load_relevance(relevance_path)

    def _load_relevance(self, path: str) -> dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def precision_at_k(self, query: str, results: list[str], k: int = 10) -> float:
        relevant_docs = set(self.relevance.get(query, []))
        if not relevant_docs:
            return 0.0

        top_k_docs = results[:k]
        hits = sum(1 for doc in top_k_docs if doc in relevant_docs)

        return hits / k
