class QueryExpander:
    """
    Simple synonym-based query expansion using synonyms.txt file.

    File format:
      word:syn1,syn2,syn3
    """

    def __init__(self, synonyms_map: dict[str, list[str]]):
        self.synonyms_map = synonyms_map

    @staticmethod
    def load_synonyms(file_path: str) -> dict[str, list[str]]:
        synonyms = {}

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or ":" not in line:
                        continue

                    word, syns = line.split(":", 1)
                    word = word.strip()
                    syn_list = [s.strip() for s in syns.split(",") if s.strip()]

                    if word and syn_list:
                        synonyms[word] = syn_list

        except FileNotFoundError:
            pass

        return synonyms

    def expand(self, tokens: list[str]) -> list[str]:
        expanded = list(tokens)

        for token in tokens:
            if token in self.synonyms_map:
                expanded.extend(self.synonyms_map[token])

        return expanded
