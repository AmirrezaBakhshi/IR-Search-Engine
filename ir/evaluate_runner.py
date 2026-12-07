import json
from config import (
    DOCUMENTS_DIR,
    STORAGE_DIR,
    SYNONYMS_FILE,
    RELEVANCE_FILE,
    ENABLE_STEMMING
)

from ir.engine import IREngine
from ir.query_expansion import QueryExpander
from ir.evaluation import Evaluator


def run_evaluation(k_values=(5, 10)):
    """
    Runs evaluation for all queries defined in relevance.json.
    Prints Precision@k for each query before and after query expansion.

    This script is meant for course evaluation requirements.
    """

    # Load IR Engine
    engine = IREngine(DOCUMENTS_DIR, STORAGE_DIR, enable_stemming=ENABLE_STEMMING)

    # Load prebuilt index if available, otherwise build it
    try:
        engine.load_all()
        print("[INFO] Loaded existing index from storage/")
    except Exception:
        print("[INFO] Index not found. Building index...")
        engine.build_all()

    # Load synonym expander
    synonyms_map = QueryExpander.load_synonyms(SYNONYMS_FILE)
    expander = QueryExpander(synonyms_map)

    # Load evaluator + relevance judgments
    evaluator = Evaluator(RELEVANCE_FILE)

    # Load relevance queries (keys are test queries)
    with open(RELEVANCE_FILE, "r", encoding="utf-8") as f:
        relevance_data = json.load(f)

    queries = list(relevance_data.keys())

    print("\n=============================")
    print("   INFORMATION RETRIEVAL EVAL")
    print("=============================\n")

    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 60)

        # Search without expansion
        results_before = engine.search(query, top_k=max(k_values), expander=None)
        docs_before = [doc_id for doc_id, score in results_before]

        # Search with expansion
        results_after = engine.search(query, top_k=max(k_values), expander=expander)
        docs_after = [doc_id for doc_id, score in results_after]

        # Print top results (for report)
        print("Top Results (Before Expansion):")
        for rank, (doc_id, score) in enumerate(results_before, start=1):
            print(f"  {rank:02d}. {doc_id:<10} Score={score:.6f}")

        print("\nTop Results (After Expansion):")
        for rank, (doc_id, score) in enumerate(results_after, start=1):
            print(f"  {rank:02d}. {doc_id:<10} Score={score:.6f}")

        # Precision@k
        print("\nPrecision Results:")
        for k in k_values:
            p_before = evaluator.precision_at_k(query, docs_before, k=k)
            p_after = evaluator.precision_at_k(query, docs_after, k=k)

            print(f"  Precision@{k} Before Expansion: {p_before:.3f}")
            print(f"  Precision@{k} After  Expansion: {p_after:.3f}")

    print("\n=============================")
    print(" Evaluation Completed")
    print("=============================\n")


if __name__ == "__main__":
    run_evaluation(k_values=(5, 10))
