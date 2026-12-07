from ir.engine import IREngine


def test_engine_builds_persists_loads_and_searches_index(tmp_path):
    documents = tmp_path / "documents"
    storage = tmp_path / "storage"
    documents.mkdir()
    (documents / "apple.txt").write_text("Apple orchard fruit harvest", encoding="utf-8")
    (documents / "ocean.txt").write_text("Ocean waves and coastal water", encoding="utf-8")

    IREngine(str(documents), str(storage), enable_stemming=True).build_all()
    loaded = IREngine(str(documents), str(storage), enable_stemming=True)
    loaded.load_all()
    results = loaded.search("apple harvest", top_k=5)

    assert results and results[0][0] == "apple.txt"
    for filename in ("dictionary.json", "inverted_index.json", "compressed_index.json", "tfidf.json", "docid_mapping.json"):
        assert (storage / filename).is_file()


def test_rebuild_does_not_retain_removed_documents(tmp_path):
    documents, storage = tmp_path / "documents", tmp_path / "storage"
    documents.mkdir()
    (documents / "old.txt").write_text("obsolete archive", encoding="utf-8")
    engine = IREngine(str(documents), str(storage))
    engine.build_all()
    (documents / "old.txt").unlink()
    (documents / "new.txt").write_text("current collection", encoding="utf-8")
    engine.build_all()
    assert "obsolete" not in engine.dictionary
    assert "old.txt" not in engine.doc_vectors
    assert engine.search("current")[0][0] == "new.txt"


def test_search_before_index_initialization_fails_clearly(tmp_path):
    engine = IREngine(str(tmp_path), str(tmp_path / "storage"))
    try:
        engine.search("anything")
    except RuntimeError as error:
        assert "index is not ready" in str(error)
    else:
        raise AssertionError("Expected an uninitialized-index error.")
