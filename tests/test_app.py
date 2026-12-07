import app as web_app


def test_home_page_renders_search_form():
    response = web_app.app.test_client().get("/")
    assert response.status_code == 200
    assert b"Search Documents" in response.data


def test_empty_search_is_rejected_without_loading_index(monkeypatch):
    monkeypatch.setattr(web_app, "_index_ready", False)
    def unexpected_load():
        raise AssertionError("Index should not load for an empty query.")
    monkeypatch.setattr(web_app, "ensure_index_ready", unexpected_load)

    response = web_app.app.test_client().post("/search", data={"query": "   "})

    assert response.status_code == 200
    assert b"Query cannot be empty" in response.data


def test_overlong_search_is_rejected(monkeypatch):
    monkeypatch.setattr(web_app, "_index_ready", False)
    def unexpected_load():
        raise AssertionError("Index should not load for an overlong query.")
    monkeypatch.setattr(web_app, "ensure_index_ready", unexpected_load)

    response = web_app.app.test_client().post("/search", data={"query": "x" * 501})

    assert response.status_code == 200
    assert b"500 characters or fewer" in response.data


def test_document_route_rejects_missing_documents():
    response = web_app.app.test_client().get("/document/../../etc/passwd")
    assert response.status_code in (404, 308)
