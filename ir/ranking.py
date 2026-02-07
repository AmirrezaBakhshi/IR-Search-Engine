import re


class RankingBooster:
    """
    Adds search-engine-like ranking improvements.
    TF-IDF alone is bag-of-words and ignores phrase order.
    This booster gives extra score if the exact phrase appears.
    """

    def __init__(self, phrase_boost: float = 0.35):
        self.phrase_boost = phrase_boost

    def normalize_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def phrase_exists(self, doc_text: str, query: str) -> bool:
        doc_text = self.normalize_text(doc_text)
        query = self.normalize_text(query)

        if not query:
            return False

        return query in doc_text

    def apply_phrase_boost(self, base_score: float, doc_text: str, query: str) -> float:
        """
        If the exact query phrase exists, boost similarity score.
        """
        if self.phrase_exists(doc_text, query):
            return base_score + self.phrase_boost

        return base_score
