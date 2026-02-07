from collections import defaultdict

class DictionaryBuilder:
    """
    Builds dictionary:
        term -> df
    """

    def __init__(self):
        self.df = defaultdict(int)

    def build(self, docs_tokens: dict[str, list[str]]) -> dict[str, int]:
        for doc_id, tokens in docs_tokens.items():
            unique_terms = set(tokens)
            for term in unique_terms:
                self.df[term] += 1

        return dict(self.df)
