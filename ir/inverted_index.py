from collections import defaultdict

class InvertedIndexBuilder:
    """
    Builds inverted index:
        term -> sorted list of docIDs
    """

    def __init__(self):
        self.index = defaultdict(set)

    def build(self, docs_tokens: dict[str, list[str]]) -> dict[str, list[str]]:
        for doc_id, tokens in docs_tokens.items():
            for term in set(tokens):
                self.index[term].add(doc_id)

        # Convert sets to sorted lists for stable output
        return {term: sorted(list(doc_ids)) for term, doc_ids in self.index.items()}
