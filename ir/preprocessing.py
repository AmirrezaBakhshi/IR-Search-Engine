import re
from nltk.stem import PorterStemmer

class Preprocessor:
    """
    Handles text normalization and tokenization.
    This class is used for both documents and queries.
    """

    def __init__(self, enable_stemming: bool = False):
        self.enable_stemming = enable_stemming
        self.stemmer = PorterStemmer() if enable_stemming else None

    def normalize(self, text: str) -> str:
        text = text.lower()
        # Keep only alphabetic chars and spaces
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> list[str]:
        text = self.normalize(text)
        tokens = text.split()

        if self.enable_stemming:
            tokens = [self.stemmer.stem(t) for t in tokens]

        return tokens
