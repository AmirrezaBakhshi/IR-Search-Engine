import json


class Evaluator:
    """Computes Precision@k for ranked retrieval results."""

    def __init__(self, relevance_path: str):
        self.relevance = self._load_relevance(relevance_path)

    def _load_relevance(self, path: str) -> dict:
        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict):
            raise ValueError("Relevance judgments must be a JSON object.")
        return data

    def precision_at_k(self, query: str, results: list[str], k: int = 10) -> float:
        if k <= 0:
            return 0.0
        relevant_docs = set(self.relevance.get(query, []))
        if not relevant_docs:
            return 0.0

        # Precision@k uses k as its denominator, even when fewer than k
        # documents are returned; unfilled ranks count as non-relevant.
        hits = sum(1 for doc in results[:k] if doc in relevant_docs)
        return hits / k
