"""Regression test for image-fusion fallback wiring in `search_manual`
(src/agent/tools.py).

`src/agent/fusion.py` (rrf_fuse, should_fuse_image_index,
search_figure_embeddings) was built for exactly this case -- text search
ranking the wrong chunk above the figure that actually illustrates the
answer, which measurably happens more on a school textbook's activity prose
than a repair manual's numbered steps -- but was never actually called from
`search_manual`, so it never ran. This guards that the fallback fires when
the top reranked result is low-confidence and that it attaches the
image-similarity index's top figure even though no retrieved text chunk
referenced it.

Also guards the run-scoped budget (MAX_FUSED_FIGURES_PER_RUN): found live
that a model reformulating an unanswerable query several times in one turn
triggered the fusion fallback fresh on every single call, each one pulling
in more "nearest available but not actually relevant" figures -- since a
real live measurement showed cosine distance does NOT reliably separate
relevant from irrelevant at small corpus sizes (see tools.py module
docstring), the fix bounds total fusion-sourced images per RUN, not by
trying to threshold relevance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agno.run import RunContext

from src.agent.tools import MAX_FUSED_FIGURES_PER_RUN, FigureRecord, create_search_manual_tool


def _run_ctx(run_id: str = "test-run") -> RunContext:
    return RunContext(run_id=run_id, session_id="test-session")


@dataclass
class _FakeDoc:
    content: str
    meta_data: dict = field(default_factory=dict)
    reranking_score: float | None = None


class _FakeKnowledge:
    def __init__(self, docs):
        self._docs = docs

    def search(self, query: str):
        return self._docs


class _FakeConnCtx:
    def __enter__(self):
        return object()

    def __exit__(self, *args):
        return False


def test_low_confidence_text_match_falls_back_to_image_similarity_index(monkeypatch):
    # Text search's only hit is a low-confidence body chunk with no figure_number --
    # exactly the shape that left a real figure unattached in production.
    docs = [_FakeDoc(content="body prose", meta_data={"manual_id": "m1"}, reranking_score=0.1)]

    def fake_get_figure(manual_id, figure_number):
        assert (manual_id, figure_number) == ("m1", "p41-5")
        return FigureRecord(figure_id="m1:fig-p41-5", crop_object_key="crops/m1/p41-5.png")

    monkeypatch.setattr("src.agent.tools.get_figure", fake_get_figure)
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", lambda key: b"fake-png-bytes")
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: ["m1:fig-p41-5"])

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="where is the image", run_context=_run_ctx())

    assert result.images is not None
    assert [img.id for img in result.images] == ["m1:fig-p41-5"]


def test_high_confidence_match_with_its_own_figure_does_not_trigger_fusion(monkeypatch):
    # The top result already confidently resolved to a figure of its own --
    # the one case that legitimately doesn't need the extra lookup.
    docs = [
        _FakeDoc(
            content="Step 2: Rotate the two blue fuser handles.",
            meta_data={"manual_id": "m1", "figure_number": "1-12"},
            reranking_score=0.9,
        )
    ]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fusion should not run when the top match already has its own figure")

    monkeypatch.setattr("src.agent.tools.embed_query_text", fail_if_called)
    monkeypatch.setattr("src.agent.tools.get_figure", lambda manual_id, figure_number: None)

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="a well matched query", run_context=_run_ctx())

    assert result.images is None


def test_high_confidence_text_match_with_no_figure_still_triggers_fusion(monkeypatch):
    # A confidently-ranked prose chunk with no figure_number at all used to
    # block the fallback -- exactly the shape that left a real, relevant
    # figure unattached for a textbook's conceptual (non-procedural) content,
    # since text-search confidence in the PROSE says nothing about whether a
    # better-matching figure exists elsewhere.
    docs = [_FakeDoc(content="exact match text, no figure here", meta_data={"manual_id": "m1"}, reranking_score=0.9)]

    def fake_get_figure(manual_id, figure_number):
        assert (manual_id, figure_number) == ("m1", "p41-5")
        return FigureRecord(figure_id="m1:fig-p41-5", crop_object_key="crops/m1/p41-5.png")

    monkeypatch.setattr("src.agent.tools.get_figure", fake_get_figure)
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", lambda key: b"fake-png-bytes")
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: ["m1:fig-p41-5"])

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="a well matched query with no figure reference", run_context=_run_ctx())

    assert result.images is not None
    assert [img.id for img in result.images] == ["m1:fig-p41-5"]


def test_fusion_failure_does_not_break_the_text_answer(monkeypatch):
    docs = [_FakeDoc(content="body prose", meta_data={"manual_id": "m1"}, reranking_score=0.0)]

    def fake_embed_query_text(query):
        raise RuntimeError("OpenRouter is down")

    monkeypatch.setattr("src.agent.tools.embed_query_text", fake_embed_query_text)

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="query", run_context=_run_ctx())

    assert result.images is None
    assert result.content is not None


def test_repeated_calls_in_the_same_run_do_not_resend_an_already_attached_figure(monkeypatch):
    """The actual bug reported live: a model reformulating the same
    unanswerable query re-called search_manual 7 times in one turn, and
    because dedup state used to be created fresh inside each call, the same
    figure got re-fetched and re-attached as fresh image bytes every single
    time -- 2.5MB of raw image bytes sent to the model 7 times over,
    exhausting the reasoning budget. Same run_id across calls must dedupe."""
    docs = [_FakeDoc(content="exact match text, no figure here", meta_data={"manual_id": "m1"}, reranking_score=0.9)]

    fetch_count = {"n": 0}

    def fake_get_figure(manual_id, figure_number):
        return FigureRecord(figure_id="m1:fig-p41-5", crop_object_key="crops/m1/p41-5.png")

    def fake_get_crop_bytes(key):
        fetch_count["n"] += 1
        return b"fake-png-bytes"

    monkeypatch.setattr("src.agent.tools.get_figure", fake_get_figure)
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", fake_get_crop_bytes)
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: ["m1:fig-p41-5"])

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    run_context = _run_ctx("shared-run")

    first = tool(query="attempt 1", run_context=run_context)
    second = tool(query="attempt 2, reworded", run_context=run_context)
    third = tool(query="attempt 3, reworded again", run_context=run_context)

    assert [img.id for img in first.images] == ["m1:fig-p41-5"]
    assert second.images is None
    assert third.images is None
    assert fetch_count["n"] == 1


def test_different_run_ids_each_get_a_fresh_dedup_state(monkeypatch):
    # A figure correctly re-attached in a later, unrelated turn must not be
    # suppressed by an earlier turn's dedup state -- state is per-run_id,
    # not global for the agent's whole process lifetime.
    docs = [_FakeDoc(content="exact match text, no figure here", meta_data={"manual_id": "m1"}, reranking_score=0.9)]

    monkeypatch.setattr(
        "src.agent.tools.get_figure",
        lambda manual_id, figure_number: FigureRecord(figure_id="m1:fig-p41-5", crop_object_key="crops/m1/p41-5.png"),
    )
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", lambda key: b"fake-png-bytes")
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: ["m1:fig-p41-5"])

    tool = create_search_manual_tool(_FakeKnowledge(docs))

    first_run = tool(query="question", run_context=_run_ctx("run-1"))
    second_run = tool(query="question", run_context=_run_ctx("run-2"))

    assert [img.id for img in first_run.images] == ["m1:fig-p41-5"]
    assert [img.id for img in second_run.images] == ["m1:fig-p41-5"]


def test_fusion_budget_is_shared_across_calls_within_one_run(monkeypatch):
    # Each call offers 2 distinct new candidate figures via fusion --
    # MAX_FUSED_FIGURES_PER_RUN (3) must cap the RUNNING total across calls,
    # not reset the budget fresh on every call.
    docs = [_FakeDoc(content="prose", meta_data={"manual_id": "m1"}, reranking_score=0.9)]

    call_number = {"n": 0}

    def fake_search_figure_embeddings(conn, manual_id, emb):
        call_number["n"] += 1
        n = call_number["n"]
        return [f"m1:fig-x{n}a", f"m1:fig-x{n}b"]

    monkeypatch.setattr(
        "src.agent.tools.get_figure",
        lambda manual_id, figure_number: FigureRecord(figure_id=f"m1:fig-{figure_number}", crop_object_key=f"crops/{figure_number}.png"),
    )
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", lambda key: b"fake-png-bytes")
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", fake_search_figure_embeddings)

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    run_context = _run_ctx("shared-run")

    first = tool(query="attempt 1", run_context=run_context)
    second = tool(query="attempt 2", run_context=run_context)

    total_images = len(first.images or []) + len(second.images or [])
    assert total_images == MAX_FUSED_FIGURES_PER_RUN


def test_fusion_lookup_is_skipped_once_run_budget_is_exhausted(monkeypatch):
    # Once the run's fusion budget is spent, later calls must not even make
    # the embedding/DB round-trip -- not just discard extra results after
    # paying for them.
    docs = [_FakeDoc(content="prose", meta_data={"manual_id": "m1"}, reranking_score=0.9)]

    monkeypatch.setattr(
        "src.agent.tools.get_figure",
        lambda manual_id, figure_number: FigureRecord(figure_id=f"m1:fig-{figure_number}", crop_object_key=f"crops/{figure_number}.png"),
    )
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", lambda key: b"fake-png-bytes")
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr(
        "src.agent.tools.search_figure_embeddings",
        lambda conn, manual_id, emb: ["m1:fig-x1a", "m1:fig-x1b", "m1:fig-x1c"],
    )

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    run_context = _run_ctx("shared-run")

    tool(query="attempt 1", run_context=run_context)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fusion lookup must not run once this run's budget is exhausted")

    monkeypatch.setattr("src.agent.tools.embed_query_text", fail_if_called)

    tool(query="attempt 2", run_context=run_context)


def test_figure_similarity_query_matches_the_expression_the_hnsw_index_is_built_on():
    """`figure_embeddings.embedding` is 3072-dim, past the 2000-dimension cap
    on `vector` -- so the index is built on the `halfvec` cast instead. An
    expression index is only usable by a query whose expression matches it
    exactly, so dropping the cast from either side silently reverts figure
    fusion to a sequential scan without changing a single result."""
    import inspect
    from pathlib import Path

    from src.agent import fusion

    query = inspect.getsource(fusion.search_figure_embeddings)
    schema = Path("src/ingestion/schema.sql").read_text()

    assert "embedding::halfvec(3072) <=> %s::halfvec(3072)" in query
    assert "(embedding::halfvec(3072)) halfvec_cosine_ops" in schema
