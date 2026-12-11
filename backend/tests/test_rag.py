import math

from app.rag.bm25 import BM25Index
from app.rag.context import EvidencePool, build_prompt_context
from app.rag.embeddings import HashingEmbedder
from app.rag.text import extract_numbers, parse_number, stem


def test_hashing_embedder_is_deterministic_and_normalized():
    emb = HashingEmbedder(256)
    a1, a2 = emb.embed_documents(["Net debt rose sharply", "Net debt rose sharply"])
    assert a1 == a2
    assert math.isclose(sum(v * v for v in a1), 1.0, rel_tol=1e-6)


def test_hashing_embedder_ranks_lexically_related_text_higher():
    emb = HashingEmbedder(1024)
    q = emb.embed_query("customer concentration risk")
    near, far = emb.embed_documents(["The largest customers create concentration risk.",
                                     "Emissions fell thanks to electric trucks."])
    cos = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert cos(q, near) > cos(q, far)


def test_bm25_ranks_matching_document_first_and_respects_filter():
    index = BM25Index()
    index.build([("a", "refinancing risk for the term loan"), ("b", "fuel price risk"),
                 ("c", "drought and water scarcity")])
    results = index.search("term loan refinancing", top_k=3)
    assert results[0][0] == "a"
    assert index.search("term loan refinancing", allowed_ids={"b", "c"}) == []


def test_number_parsing_and_stemming():
    assert parse_number("1,840") == 1840
    assert parse_number("412.6") == 412.6
    assert extract_numbers("Revenue was EUR 412.6 million (2024: 389.1), 38% share") == [
        412.6, 2024.0, 389.1, 38.0]
    assert stem("hedged") == stem("hedge")
    assert stem("risks") == stem("risk")


def test_retriever_returns_full_provenance(container, sample_ids):
    passages = container.retriever.search("customer concentration largest customers", 5)
    assert passages
    for p in passages:
        chunk = container.db.get_chunk(p.chunk_id)
        assert chunk is not None and chunk["text"] == p.text
        assert chunk["page_number"] == p.page_number
        assert p.filename in sample_ids


def test_retriever_document_filter_and_modes(container, sample_ids):
    halcyon = sample_ids["halcyon_agritech_interim_report_h1_2025.pdf"]
    for mode in ("hybrid", "vector", "bm25"):
        results = container.retriever.search("drought water scarcity", 3, [halcyon], mode)
        assert results, mode
        assert {r.document_id for r in results} == {halcyon}
    assert container.retriever.search("", 3) == []
    assert container.retriever.search("risk", 3, document_ids=["does-not-exist"]) == []


def test_bm25_baseline_finds_exact_figure(container):
    results = container.retriever.search("EUR 120 million term loan matures March 2027", 3, mode="bm25")
    assert any("term loan" in r.text for r in results)


def test_evidence_pool_deduplicates_and_builds_fenced_context(container):
    pool = EvidencePool()
    passages = container.retriever.search("ransomware attack booking systems", 2)
    e1 = pool.add(passages[0], "Q1")
    e1b = pool.add(passages[0], "Q2")
    assert e1 is e1b and e1.question_ids == ["Q1", "Q2"] and len(pool) == 1
    context = build_prompt_context(pool.all())
    assert "untrusted DATA" in context
    assert f'<evidence id="{e1.id}"' in context


def test_sentence_transformer_wrapper_with_stand_in_model(monkeypatch):
    """The real model cannot be downloaded in CI; a stand-in checks the wrapper logic."""
    import sys
    import types

    from app.rag.embeddings import SentenceTransformerEmbedder

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, texts, normalize_embeddings, show_progress_bar):
            assert normalize_embeddings is True
            return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=FakeModel))
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    assert embedder.id == "st-sentence-transformers-all-minilm-l6-v2"
    assert embedder.is_semantic and embedder.dimensions == 3
    assert embedder.embed_documents(["a", "b"]) == [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def test_container_falls_back_to_hashing_when_semantic_model_unavailable(tmp_path, monkeypatch):
    import sys

    from app.core.config import Settings
    from app.services.container import build_container

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import fails
    container = build_container(Settings(storage_dir=tmp_path, app_env="test",
                                         embedding_provider="sentence_transformers"))
    try:
        assert container.embedder.id.startswith("hashing")
        assert "hashing embeddings instead" in (container.embedding_warning or "")
    finally:
        container.shutdown()


def test_equal_scores_are_broken_on_the_place_in_the_corpus_not_on_a_fresh_id():
    """A chunk id starts with the document's id, a uuid made at upload, so a tie broken on it
    ranks the same documents differently from one run to the next."""
    from app.rag.retriever import _ranking_key
    tied = [("b.pdf", 2, 0), ("a.pdf", 7, 1), ("a.pdf", 7, 0)]
    assert sorted(tied, key=lambda c: _ranking_key(0.5, *c)) == [
        ("a.pdf", 7, 0), ("a.pdf", 7, 1), ("b.pdf", 2, 0)]
    assert _ranking_key(0.9, "z.pdf", 9, 9) < _ranking_key(0.5, "a.pdf", 1, 0)


def test_hybrid_results_are_returned_in_that_order(container):
    from app.rag.retriever import _ranking_key
    passages = container.retriever.search("customer concentration largest customers", 6)
    assert passages
    keys = [_ranking_key(p.score, p.filename, p.page_number, p.chunk_index) for p in passages]
    assert keys == sorted(keys)
