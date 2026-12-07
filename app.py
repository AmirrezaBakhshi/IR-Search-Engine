import os
import time
from flask import Flask, render_template, request, abort
from config import DOCUMENTS_DIR, STORAGE_DIR, SYNONYMS_FILE, TOP_K_DEFAULT, ENABLE_STEMMING
from ir.engine import IREngine
from ir.query_expansion import QueryExpander
from ir.preprocessing import Preprocessor
from ir.snippets import SnippetGenerator

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
MAX_QUERY_LENGTH = 500

engine = IREngine(DOCUMENTS_DIR, STORAGE_DIR, enable_stemming=ENABLE_STEMMING)
_index_ready = False


def ensure_index_ready():
    """Load or build the search index on first use, not during module import."""
    global _index_ready
    if _index_ready:
        return
    dictionary_path = os.path.join(STORAGE_DIR, "dictionary.json")
    if os.path.isfile(dictionary_path):
        engine.load_all()
    else:
        engine.build_all()
    _index_ready = True


expander = QueryExpander(QueryExpander.load_synonyms(SYNONYMS_FILE))
preprocessor = Preprocessor(enable_stemming=ENABLE_STEMMING)
snippet_generator = SnippetGenerator(snippet_length=240)


def safe_read_document(doc_id: str) -> str:
    """Read an indexed document without allowing traversal or symlink escapes."""
    if not doc_id or os.path.basename(doc_id) != doc_id:
        return ""
    root = os.path.realpath(DOCUMENTS_DIR)
    path = os.path.realpath(os.path.join(root, doc_id))
    if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/search", methods=["POST"])
def search():
    query = request.form.get("query", "").strip()
    try:
        top_k = max(1, min(50, int(request.form.get("top_k", TOP_K_DEFAULT))))
    except (TypeError, ValueError):
        top_k = TOP_K_DEFAULT
    use_expansion = request.form.get("use_expansion") == "on"

    if not query:
        return render_template("index.html", error="Query cannot be empty.")
    if len(query) > MAX_QUERY_LENGTH:
        return render_template("index.html", error=f"Query must be {MAX_QUERY_LENGTH} characters or fewer.")

    ensure_index_ready()
    started = time.perf_counter()
    query_tokens = preprocessor.tokenize(query)
    expanded_tokens = expander.expand(query_tokens) if use_expansion else query_tokens
    before = engine.search(query, top_k=top_k)
    after = engine.search(query, top_k=top_k, expander=expander) if use_expansion else []

    def enrich(results, terms):
        output = []
        for doc_id, score in results:
            content = safe_read_document(doc_id)
            snippet = snippet_generator.generate_snippet(content, terms)
            stats = snippet_generator.document_stats(content)
            output.append({
                "doc_id": doc_id, "score": score,
                "snippet": snippet_generator.highlight_terms_html(snippet, terms),
                "matches": snippet_generator.count_matches(content, terms),
                "words": stats["words"], "characters": stats["characters"],
            })
        return output

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return render_template(
        "results.html", query=query, top_k=top_k, use_expansion=use_expansion,
        query_tokens=query_tokens, expanded_tokens=expanded_tokens,
        results_before=enrich(before, query_tokens),
        results_after=enrich(after, expanded_tokens) if use_expansion else [],
        elapsed_ms=elapsed_ms,
    )


@app.route("/document/<doc_id>", methods=["GET"])
def document_view(doc_id):
    content = safe_read_document(doc_id)
    if not content:
        abort(404)
    query = request.args.get("q", "").strip()
    if len(query) > MAX_QUERY_LENGTH:
        abort(400, description=f"Query must be {MAX_QUERY_LENGTH} characters or fewer.")
    tokens = preprocessor.tokenize(query) if query else []
    stats = snippet_generator.document_stats(content)
    return render_template(
        "document.html", doc_id=doc_id,
        content=snippet_generator.highlight_terms_html(content, tokens),
        query=query, words=stats["words"], characters=stats["characters"], lines=stats["lines"],
    )


if __name__ == "__main__":
    ensure_index_ready()
    app.run(host="127.0.0.1", port=5000, debug=False)
