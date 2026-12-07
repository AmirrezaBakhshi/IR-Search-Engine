import os
import json
from ir.preprocessing import Preprocessor
from ir.dictionary import DictionaryBuilder
from ir.inverted_index import InvertedIndexBuilder
from ir.compression import GapCompressor
from ir.vector_model import VectorSpaceModel
from ir.query_expansion import QueryExpander


class IREngine:
    """Orchestrates document ingestion, indexing, persistence, and search."""

    def __init__(self, docs_dir: str, storage_dir: str, enable_stemming: bool = False):
        self.docs_dir = docs_dir
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
        self.preprocessor = Preprocessor(enable_stemming=enable_stemming)
        self.docs_tokens = {}
        self.dictionary = {}
        self.inverted_index = {}
        self.doc_vectors = {}
        self.vsm = None

    def _read_documents(self) -> dict[str, str]:
        """Read regular .txt files in deterministic filename order."""
        docs = {}
        for filename in sorted(os.listdir(self.docs_dir)):
            path = os.path.join(self.docs_dir, filename)
            if filename.endswith(".txt") and os.path.isfile(path):
                with open(path, "r", encoding="utf-8", errors="ignore") as file:
                    docs[filename] = file.read()
        return docs

    def preprocess_documents(self):
        # Replace state on every rebuild; do not retain deleted documents.
        self.docs_tokens = {
            doc_id: self.preprocessor.tokenize(text)
            for doc_id, text in self._read_documents().items()
        }

    def build_dictionary(self):
        self.dictionary = DictionaryBuilder().build(self.docs_tokens)

    def build_inverted_index(self):
        self.inverted_index = InvertedIndexBuilder().build(self.docs_tokens)

    def compress_inverted_index(self) -> dict[str, list[int]]:
        doc_ids = sorted(self.docs_tokens)
        doc_to_int = {doc: index for index, doc in enumerate(doc_ids)}
        int_to_doc = {index: doc for doc, index in doc_to_int.items()}
        compressed = {
            term: GapCompressor.compress(sorted(doc_to_int[doc] for doc in docs))
            for term, docs in self.inverted_index.items()
        }
        self.save_json({"doc_to_int": doc_to_int, "int_to_doc": int_to_doc}, "docid_mapping.json")
        return compressed

    def build_vector_space_model(self):
        self.vsm = VectorSpaceModel(self.dictionary, total_docs=len(self.docs_tokens))
        self.doc_vectors = self.vsm.build_doc_vectors(self.docs_tokens)

    def save_json(self, obj, filename: str):
        path = os.path.join(self.storage_dir, filename)
        temporary_path = path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(obj, file, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)

    def load_json(self, filename: str):
        with open(os.path.join(self.storage_dir, filename), "r", encoding="utf-8") as file:
            return json.load(file)

    def build_all(self):
        self.preprocess_documents()
        self.build_dictionary()
        self.build_inverted_index()
        compressed = self.compress_inverted_index()
        self.build_vector_space_model()
        self.save_json(self.dictionary, "dictionary.json")
        self.save_json(self.inverted_index, "inverted_index.json")
        self.save_json(compressed, "compressed_index.json")
        self.save_json(self.doc_vectors, "tfidf.json")

    def load_all(self):
        self.dictionary = self.load_json("dictionary.json")
        self.inverted_index = self.load_json("inverted_index.json")
        self.doc_vectors = self.load_json("tfidf.json")
        self.vsm = VectorSpaceModel(self.dictionary, total_docs=len(self.doc_vectors))

    def search(self, query: str, top_k: int = 10, expander: QueryExpander | None = None):
        if self.vsm is None:
            raise RuntimeError("The index is not ready. Call build_all() or load_all() first.")
        if top_k <= 0:
            return []
        tokens = self.preprocessor.tokenize(query)
        if expander is not None:
            tokens = expander.expand(tokens)
        return self.vsm.search(tokens, self.doc_vectors, top_k=top_k)
