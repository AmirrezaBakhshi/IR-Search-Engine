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

        top_k_docs = results[:k]
        if not top_k_docs:
            return 0.0

        hits = sum(1 for doc in top_k_docs if doc in relevant_docs)
        # When fewer than k documents are retrieved, score only the returned set.
        return hits / len(top_k_docs)
