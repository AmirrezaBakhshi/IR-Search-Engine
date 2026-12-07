# Information Retrieval Engine

[![Tests](https://github.com/AmirrezaBakhshi/IR-Search-Engine/actions/workflows/tests.yml/badge.svg)](https://github.com/AmirrezaBakhshi/IR-Search-Engine/actions/workflows/tests.yml)

A Python and Flask document-retrieval application built around an inverted index, TF-IDF weighting, cosine similarity, and synonym-based query expansion. It includes a small sample corpus, persisted index artifacts, document previews, and a pytest regression suite.

## Retrieval pipeline

1. Read UTF-8 plain-text documents from `data/documents/`.
2. Normalize and tokenize text, with optional stemming.
3. Build a term dictionary and inverted index.
4. Construct sparse TF-IDF document vectors.
5. Rank query results using cosine similarity.
6. Optionally expand the query using the synonym mappings in `data/synonyms.txt`.
7. Generate document snippets with escaped HTML highlighting.

## Project layout

```text
.
├── app.py
├── config.py
├── data/
│   ├── documents/
│   ├── relevance.json
│   └── synonyms.txt
├── ir/
│   ├── compression.py
│   ├── dictionary.py
│   ├── engine.py
│   ├── evaluation.py
│   ├── evaluate_runner.py
│   ├── inverted_index.py
│   ├── preprocessing.py
│   ├── query_expansion.py
│   ├── ranking.py
│   ├── snippets.py
│   ├── spellcheck.py
│   └── vector_model.py
├── tests/
├── templates/
├── static/
└── storage/                 # Generated/persisted index artifacts
```

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`

## Run locally

```bash
git clone https://github.com/AmirrezaBakhshi/IR-Search-Engine.git
cd IR-Search-Engine

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
python -m nltk.downloader punkt stopwords wordnet averaged_perceptron_tagger
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The application loads an existing index or builds one on first use. Put additional `.txt` documents in `data/documents/` and rebuild the index with the programmatic example below.

## Programmatic indexing and search

```python
from config import DOCUMENTS_DIR, ENABLE_STEMMING, STORAGE_DIR
from ir.engine import IREngine

engine = IREngine(
    docs_dir=DOCUMENTS_DIR,
    storage_dir=STORAGE_DIR,
    enable_stemming=ENABLE_STEMMING,
)

engine.build_all()
results = engine.search("machine learning", top_k=10)

for document_id, score in results:
    print(f"{document_id}: {score:.4f}")
```

The search method returns `(document_id, cosine_similarity_score)` pairs, sorted by descending score.

## Tests and continuous integration

Run the regression suite:

```bash
python -m pip install pytest
python -m pytest
```

GitHub Actions runs the tests on pushes to the default branch and on pull requests. The suite covers preprocessing, document frequency, inverted indexing, gap compression, TF-IDF ranking, query expansion, safe HTML highlighting, spelling suggestions, Precision@k, index persistence/rebuilding, and Flask routes.

## Evaluation

The project includes relevance judgments in `data/relevance.json` and an evaluation runner:

```bash
python -m ir.evaluate_runner
```

Review the evaluation runner and its configured metrics before comparing results across experiments; evaluation quality depends on the relevance judgments and query set.

## Configuration

Update `config.py` to change the document and storage directories, default result count, and stemming behavior. The web interface caps submitted queries at 500 characters and limits the requested result count to 50.

## Scope

This is a compact educational information-retrieval system over local plain-text documents. It is not a distributed search service and does not claim production-scale indexing or latency guarantees.
