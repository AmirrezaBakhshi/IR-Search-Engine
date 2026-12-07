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
    preprocessor = Preprocessor(enable_stemming=True)

    assert preprocessor.tokenize("Running, RUNNERS! 123") == ["run", "runner"]


def test_dictionary_counts_document_frequency_not_term_frequency():
    builder = DictionaryBuilder()

    result = builder.build({
        "a.txt": ["apple", "apple", "pear"],
        "b.txt": ["apple", "banana"],
    })

    assert result == {"apple": 2, "pear": 1, "banana": 1}


def test_inverted_index_contains_each_document_once_per_term():
    result = InvertedIndexBuilder().build({
        "b.txt": ["apple", "apple", "pear"],
        "a.txt": ["apple", "banana"],
    })

    assert result == {
        "apple": ["a.txt", "b.txt"],
        "pear": ["b.txt"],
        "banana": ["a.txt"],
    }


def test_gap_compression_round_trips_sorted_postings():
    postings = [2, 5, 11, 20]

    compressed = GapCompressor.compress(postings)

    assert compressed == [2, 3, 6, 9]
    assert GapCompressor.decompress(compressed) == postings


def test_vector_model_ranks_matching_document_first():
    dictionary = {"apple": 2, "banana": 1}
    documents = {
        "apple.txt": {"apple": 1.0, "banana": 0.1},
        "banana.txt": {"banana": 1.0},
    }
    model = VectorSpaceModel(dictionary, total_docs=2)

    results = model.search(["apple"], documents, top_k=2)

    assert results
    assert results[0][0] == "apple.txt"
    assert results[0][1] > 0
    assert all(score > 0 for _, score in results)


def test_vector_model_returns_no_results_for_unknown_terms():
    model = VectorSpaceModel({"apple": 1}, total_docs=1)

    assert model.search(["unknown"], {"apple.txt": {"apple": 1.0}}) == []


def test_query_expansion_preserves_original_terms_and_adds_synonyms():
    expander = QueryExpander({"car": ["automobile", "vehicle"]})

    assert expander.expand(["car", "road"]) == [
        "car", "road", "automobile", "vehicle"
    ]


def test_snippet_highlighting_escapes_untrusted_html():
    generator = SnippetGenerator()

    rendered = generator.highlight_terms_html(
        "<script>alert(1)</script> Python",
        ["python"],
    )

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<mark>Python</mark>" in rendered


def test_spell_checker_corrects_close_vocabulary_terms():
    checker = SpellChecker({"python", "flask", "retrieval"})

    assert checker.suggest(["pythno", "flask"]) == ["python", "flask"]


def test_precision_at_k_uses_k_as_denominator(tmp_path):
    relevance_file = tmp_path / "relevance.json"
    relevance_file.write_text('{"search": ["a.txt"]}', encoding="utf-8")
    evaluator = Evaluator(str(relevance_file))

    assert evaluator.precision_at_k("search", ["a.txt"], k=2) == 0.5
