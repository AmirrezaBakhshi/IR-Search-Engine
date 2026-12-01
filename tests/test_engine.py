from ir.engine import IREngine


def test_engine_builds_persists_loads_and_searches_index(tmp_path):
    documents = tmp_path / "documents"
    storage = tmp_path / "storage"
    documents.mkdir()
    (documents / "apple.txt").write_text(
        "Apple orchard fruit harvest", encoding="utf-8"
    )
    (documents / "ocean.txt").write_text(
        "Ocean waves and coastal water", encoding="utf-8"
    )

    builder = IREngine(str(documents), str(storage), enable_stemming=True)
    builder.build_all()

    loaded = IREngine(str(documents), str(storage), enable_stemming=True)
    loaded.load_all()
    results = loaded.search("apple harvest", top_k=5)

    assert results
    assert results[0][0] == "apple.txt"
    assert (storage / "dictionary.json").is_file()
    assert (storage / "inverted_index.json").is_file()
    assert (storage / "compressed_index.json").is_file()
    assert (storage / "tfidf.json").is_file()
    assert (storage / "docid_mapping.json").is_file()
