import os
import time
from flask import Flask, render_template, request, abort
from config import (
    DOCUMENTS_DIR, STORAGE_DIR, SYNONYMS_FILE,
    TOP_K_DEFAULT, ENABLE_STEMMING
)

from ir.engine import IREngine
from ir.query_expansion import QueryExpander
from ir.preprocessing import Preprocessor
from ir.snippets import SnippetGenerator

app = Flask(__name__)

engine = IREngine(DOCUMENTS_DIR, STORAGE_DIR, enable_stemming=ENABLE_STEMMING)

# Load or build index
if os.path.exists(os.path.join(STORAGE_DIR, "dictionary.json")):
    engine.load_all()
else:
    engine.build_all()

# Query Expansion
synonyms_map = QueryExpander.load_synonyms(SYNONYMS_FILE)
expander = QueryExpander(synonyms_map)

# Helpers
preprocessor = Preprocessor(enable_stemming=ENABLE_STEMMING)
snippet_generator = SnippetGenerator(snippet_length=240)


def safe_read_document(doc_id: str) -> str:
    """
    Securely reads a document file from the documents directory.
    Prevents directory traversal attacks.
    """

    if ".." in doc_id or "/" in doc_id or "\\" in doc_id:
        return ""

    file_path = os.path.join(DOCUMENTS_DIR, doc_id)

    if not os.path.isfile(file_path):
        return ""

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/search", methods=["POST"])
def search():
    query = request.form.get("query", "").strip()
    top_k = request.form.get("top_k", TOP_K_DEFAULT)
    use_expansion = request.form.get("use_expansion") == "on"

    try:
        top_k = max(1, min(50, int(top_k)))
    except ValueError:
        top_k = TOP_K_DEFAULT

    if not query:
        return render_template("index.html", error="Query cannot be empty.")

    start_time = time.perf_counter()

    # Tokenize query
    query_tokens = preprocessor.tokenize(query)

    # Expand tokens if enabled
    expanded_tokens = expander.expand(query_tokens) if use_expansion else query_tokens

    # Run searches
    results_before = engine.search(query, top_k=top_k, expander=None)
    results_after = engine.search(query, top_k=top_k, expander=expander) if use_expansion else []

    # Enrich results BEFORE expansion
    enriched_before = []
    for doc_id, score in results_before:
        content = safe_read_document(doc_id)

        snippet = snippet_generator.generate_snippet(content, query_tokens)
        snippet_html = snippet_generator.highlight_terms_html(snippet, query_tokens)

        match_count = snippet_generator.count_matches(content, query_tokens)
        stats = snippet_generator.document_stats(content)

        enriched_before.append({
            "doc_id": doc_id,
            "score": score,
            "snippet": snippet_html,
            "matches": match_count,
            "words": stats["words"],
            "characters": stats["characters"]
        })

    # Enrich results AFTER expansion
    enriched_after = []
    if use_expansion:
        for doc_id, score in results_after:
            content = safe_read_document(doc_id)

            snippet = snippet_generator.generate_snippet(content, expanded_tokens)
            snippet_html = snippet_generator.highlight_terms_html(snippet, expanded_tokens)

            match_count = snippet_generator.count_matches(content, expanded_tokens)
            stats = snippet_generator.document_stats(content)

            enriched_after.append({
                "doc_id": doc_id,
                "score": score,
                "snippet": snippet_html,
                "matches": match_count,
                "words": stats["words"],
                "characters": stats["characters"]
            })

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return render_template(
        "results.html",
        query=query,
        top_k=top_k,
        use_expansion=use_expansion,
        query_tokens=query_tokens,
        expanded_tokens=expanded_tokens,
        results_before=enriched_before,
        results_after=enriched_after,
        elapsed_ms=elapsed_ms
    )


@app.route("/document/<doc_id>", methods=["GET"])
def document_view(doc_id):
    """
    Displays full document with highlighted query terms if provided in URL.
    """

    content = safe_read_document(doc_id)
    if not content:
        abort(404)

    # Optional highlighting: terms can be passed like ?q=music+travel
    query = request.args.get("q", "").strip()

    query_tokens = preprocessor.tokenize(query) if query else []

    stats = snippet_generator.document_stats(content)

    # Highlight full document content
    highlighted_content = snippet_generator.highlight_terms_html(content, query_tokens)

    return render_template(
        "document.html",
        doc_id=doc_id,
        content=highlighted_content,
        query=query,
        words=stats["words"],
        characters=stats["characters"],
        lines=stats["lines"]
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True) #0.0.0.0 for globally http://ip:5000
