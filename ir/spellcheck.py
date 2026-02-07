import re
from difflib import get_close_matches


class SpellChecker:
    """
    A lightweight spell checker based on indexed vocabulary.
    Uses difflib.get_close_matches (fast enough for small datasets).
    """

    def __init__(self, vocabulary: set[str]):
        self.vocabulary = set(vocabulary)

    def clean_token(self, token: str) -> str:
        token = token.lower().strip()
        token = re.sub(r"[^a-z]", "", token)
        return token

    def suggest(self, query_tokens: list[str], cutoff: float = 0.80) -> list[str]:
        """
        Suggest corrected tokens based on closest match from vocabulary.
        """
        corrected = []

        for token in query_tokens:
            clean = self.clean_token(token)

            if not clean:
                continue

            if clean in self.vocabulary:
                corrected.append(clean)
                continue

            matches = get_close_matches(clean, self.vocabulary, n=1, cutoff=cutoff)
            if matches:
                corrected.append(matches[0])
            else:
                corrected.append(clean)

        return corrected

    def suggest_query(self, query: str, tokenizer_func) -> str | None:
        """
        Suggests a full corrected query string.
        Returns None if no correction is needed.
        """
        tokens = tokenizer_func(query)
        corrected = self.suggest(tokens)

        corrected_query = " ".join(corrected).strip()

        # If correction does not change query, return None
        if corrected_query.lower() == query.lower().strip():
            return None

        return corrected_query
