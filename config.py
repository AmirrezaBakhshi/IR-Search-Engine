import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DOCUMENTS_DIR = os.path.join(BASE_DIR, "data", "documents")
SYNONYMS_FILE = os.path.join(BASE_DIR, "data", "synonyms.txt")
RELEVANCE_FILE = os.path.join(BASE_DIR, "data", "relevance.json")

STORAGE_DIR = os.path.join(BASE_DIR, "storage")

DICTIONARY_PATH = os.path.join(STORAGE_DIR, "dictionary.json")
INVERTED_INDEX_PATH = os.path.join(STORAGE_DIR, "inverted_index.json")
COMPRESSED_INDEX_PATH = os.path.join(STORAGE_DIR, "compressed_index.json")
TFIDF_PATH = os.path.join(STORAGE_DIR, "tfidf.json")

TOP_K_DEFAULT = 10
ENABLE_STEMMING = True
