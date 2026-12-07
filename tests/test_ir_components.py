from ir.compression import GapCompressor
from ir.dictionary import DictionaryBuilder
from ir.evaluation import Evaluator
from ir.inverted_index import InvertedIndexBuilder
from ir.preprocessing import Preprocessor
from ir.query_expansion import QueryExpander
from ir.snippets import SnippetGenerator
from ir.spellcheck import SpellChecker
from ir.vector_model import VectorSpaceModel


def test_preprocessor_normalizes_and_stems_consistently():
    assert Preprocessor(enable_stemming=True).tokenize("Running, RUNNERS! 123") == ["run", "runner"]


def test_dictionary_counts_document_frequency_not_term_frequency():
    result = DictionaryBuilder().build({"a.txt": ["apple", "apple", "pear"], "b.txt": ["apple", "banana"]})
    assert result == {"apple": 2, "pear": 1, "banana": 1}


def test_inverted_index_contains_each_document_once_per_term():
    result = InvertedIndexBuilder().build({"b.txt": ["apple", "apple", "pear"], "a.txt": ["apple", "banana"]})
    assert result == {"apple": ["a.txt", "b.txt"], "pear": ["b.txt"], "banana": ["a.txt"]}


def test_gap_compression_round_trips_sorted_postings():
    postings = [2, 5, 11, 20]
    compressed = GapCompressor.compress(postings)
    assert compressed == [2, 3, 6, 9]
    assert GapCompressor.decompress(compressed) == postings


def test_vector_model_ranks_matching_document_first():
    model = VectorSpaceModel({"apple": 2, "banana": 1}, total_docs=2)
    docs = {"apple.txt": {"apple": 1.0, "banana": 0.1}, "banana.txt": {"banana": 1.0}}
    results = model.search(["apple"], docs, top_k=2)
    assert results and results[0][0] == "apple.txt"
    assert all(score > 0 for _, score in results)


def test_vector_model_returns_no_results_for_unknown_terms():
    assert VectorSpaceModel({"apple": 1}, 1).search(["unknown"], {"apple.txt": {"apple": 1.0}}) == []


def test_query_expansion_preserves_original_terms_and_adds_synonyms():
    assert QueryExpander({"car": ["automobile", "vehicle"]}).expand(["car", "road"]) == ["car", "road", "automobile", "vehicle"]


def test_snippet_highlighting_escapes_untrusted_html():
    rendered = SnippetGenerator().highlight_terms_html("<script>alert(1)</script> Python", ["python"])
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert "<mark>Python</mark>" in rendered


def test_spell_checker_corrects_close_vocabulary_terms():
    assert SpellChecker({"python", "flask", "retrieval"}).suggest(["pythno", "flask"]) == ["python", "flask"]


def test_precision_at_k_uses_available_results_when_fewer_than_k(tmp_path):
    path = tmp_path / "relevance.json"
    path.write_text('{"search": ["a.txt"]}', encoding="utf-8")
    evaluator = Evaluator(str(path))
    assert evaluator.precision_at_k("search", ["a.txt"], k=10) == 1.0
    assert evaluator.precision_at_k("search", ["a.txt", "b.txt"], k=2) == 0.5
    assert evaluator.precision_at_k("search", ["a.txt"], k=0) == 0.0
