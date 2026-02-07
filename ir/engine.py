import os
import json
from ir.preprocessing import Preprocessor
from ir.dictionary import DictionaryBuilder
from ir.inverted_index import InvertedIndexBuilder
from ir.compression import GapCompressor
from ir.vector_model import VectorSpaceModel
from ir.query_expansion import QueryExpander


class IREngine:
    """
    Main orchestrator for IR pipeline.
    Responsible for indexing + searching.
    """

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
        docs = {}
        for filename in os.listdir(self.docs_dir):
            if filename.endswith(".txt"):
                path = os.path.join(self.docs_dir, filename)

                # Safe read (avoid crashing on bad encoding)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    docs[filename] = f.read()

        return docs

    def preprocess_documents(self):
        docs = self._read_documents()
        for doc_id, text in docs.items():
            self.docs_tokens[doc_id] = self.preprocessor.tokenize(text)

    def build_dictionary(self):
        builder = DictionaryBuilder()
        self.dictionary = builder.build(self.docs_tokens)

    def build_inverted_index(self):
        builder = InvertedIndexBuilder()
        self.inverted_index = builder.build(self.docs_tokens)

    def compress_inverted_index(self) -> dict[str, list[int]]:
        """
        Compression requires numeric docIDs.
        We map filenames to integers for compression only.
        """
        doc_ids_sorted = sorted(self.docs_tokens.keys())
        doc_to_int = {doc: i for i, doc in enumerate(doc_ids_sorted)}
        int_to_doc = {i: doc for doc, i in doc_to_int.items()}

        compressed = {}
        for term, docs in self.inverted_index.items():
            numeric_ids = sorted(doc_to_int[d] for d in docs)
            compressed[term] = GapCompressor.compress(numeric_ids)

        # store mapping for decompression usage
        mapping_path = os.path.join(self.storage_dir, "docid_mapping.json")
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump({"doc_to_int": doc_to_int, "int_to_doc": int_to_doc}, f, indent=2)

        return compressed

    def build_vector_space_model(self):
        self.vsm = VectorSpaceModel(self.dictionary, total_docs=len(self.docs_tokens))
        self.doc_vectors = self.vsm.build_doc_vectors(self.docs_tokens)

    def save_json(self, obj, filename: str):
        path = os.path.join(self.storage_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    def load_json(self, filename: str):
        path = os.path.join(self.storage_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def build_all(self):
        """
        Runs full indexing pipeline.
        """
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
        """
        Loads prebuilt index structures from disk.
        """
        self.dictionary = self.load_json("dictionary.json")
        self.inverted_index = self.load_json("inverted_index.json")
        self.doc_vectors = self.load_json("tfidf.json")

        self.vsm = VectorSpaceModel(self.dictionary, total_docs=len(self.doc_vectors))
        self.vsm.compute_idf()

    def search(self, query: str, top_k: int = 10, expander: QueryExpander | None = None):
        query_tokens = self.preprocessor.tokenize(query)

        if expander is not None:
            query_tokens = expander.expand(query_tokens)

        results = self.vsm.search(query_tokens, self.doc_vectors, top_k=top_k)
        return results
