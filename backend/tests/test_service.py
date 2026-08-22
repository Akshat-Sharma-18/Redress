"""Tests for `build_pipeline`'s wiring, not the pipeline itself.

The pipeline and gate have their own tests with a scripted FakeLLM. What is
under test here is narrower: that an uploaded document set turns into the
right retriever wiring, and in particular that the ensemble cross-check
(`AuditPipeline.secondary_retrievers`) only gets built when a second
embedding model is actually named -- see `app/agents/gate.py`'s
`_ensemble_check` docstring on why a reused embedder would make that check
decorative.

No Ollama connection: `OllamaEmbedder` is monkeypatched to the same
deterministic `FakeEmbedder` the rest of the suite uses, so this stays part
of the "no external service required" test property.
"""

from __future__ import annotations

from app.api import service
from app.ingestion.extract import ExtractedDocument
from tests.conftest import FakeEmbedder


def _request(**kwargs) -> service.AuditRequest:
    denial = ExtractedDocument(text="We denied your claim.", filename="denial.txt")
    policy = ExtractedDocument(
        text="Section 1.1 Coverage\n\nCovered services are covered.",
        filename="policy.txt",
    )
    return service.AuditRequest(denial=denial, policies=[policy], **kwargs)


def _patch_embedder(monkeypatch):
    monkeypatch.setattr(
        service,
        "OllamaEmbedder",
        lambda model, host: FakeEmbedder(name=model, salt=model),
    )


def test_no_secondary_retrievers_when_embed_model_2_is_unset(monkeypatch):
    _patch_embedder(monkeypatch)
    pipeline, _ = service.build_pipeline(_request(), embed_model_2="")
    assert pipeline.secondary_retrievers is None


def test_secondary_retrievers_built_when_embed_model_2_is_named(monkeypatch):
    _patch_embedder(monkeypatch)
    pipeline, _ = service.build_pipeline(_request(), embed_model_2="fake-secondary")

    assert pipeline.secondary_retrievers is not None
    assert set(pipeline.secondary_retrievers) == set(pipeline.retrievers)
    # A distinct retriever instance, not the primary one reused -- reusing it
    # would make every ensemble check agree by construction.
    assert (
        pipeline.secondary_retrievers["policy"] is not pipeline.retrievers["policy"]
    )


def test_secondary_retrievers_only_cover_nonempty_corpora(monkeypatch):
    _patch_embedder(monkeypatch)
    pipeline, _ = service.build_pipeline(_request(), embed_model_2="fake-secondary")

    # No statutes were uploaded, so neither retriever set should carry one.
    assert "statute" not in pipeline.retrievers
    assert "statute" not in pipeline.secondary_retrievers
