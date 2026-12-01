from __future__ import annotations

import asyncio
import sqlite3

from core.document_ai.pdf import ParsedPage, ParsedPDF
from core.retrieval.hybrid import HybridRetriever
from core.retrieval.search import retrieve as retrieve_bm25


def _document(page_texts: list[str]) -> ParsedPDF:
    return ParsedPDF(
        page_count=len(page_texts),
        pages=tuple(
            ParsedPage(page_number=index, text=text)
            for index, text in enumerate(page_texts, start=1)
        ),
    )


class TinyEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        vectors = []
        for text in texts:
            folded = text.casefold()
            if "car" in folded or "automobile" in folded:
                vectors.append([1.0, 0.0])
            elif "vehicle" in folded:
                vectors.append([0.8, 0.6])
            else:
                vectors.append([0.0, 1.0])
        return vectors


def test_hybrid_retrieval_fuses_semantic_and_bm25_and_preserves_provenance(tmp_path) -> None:
    async def scenario() -> None:
        embed = TinyEmbedder()
        retriever = HybridRetriever(tmp_path / "index.sqlite3", embed)
        document = _document(
            [
                "An automobile is inspected every 30 days by Jordan Lee.",
                "The pump pressure is 14.2 kPa on 2024-03-18.",
            ]
        )
        semantic = await retriever.retrieve("doc-a", document, "car")
        lexical = await retriever.retrieve("doc-a", document, "14.2 kPa 2024-03-18")
        bm25 = retrieve_bm25("doc-a", document, "14.2 kPa 2024-03-18")
        assert semantic[0].evidence_id == "doc-a:p1:c0"
        assert semantic[0].page_number == 1
        assert semantic[0].document_id == "doc-a"
        assert lexical[0].evidence_id == "doc-a:p2:c0"
        assert lexical[0].evidence_id == bm25[0].evidence_id
        assert "14.2 kPa" in lexical[0].text
        assert "Jordan Lee" in semantic[0].text

    asyncio.run(scenario())


def test_index_is_persistent_and_only_reembeds_changed_chunks(tmp_path) -> None:
    async def scenario() -> None:
        database = tmp_path / "index.sqlite3"
        embed = TinyEmbedder()
        retriever = HybridRetriever(database, embed)
        original = _document(["Automobile maintenance occurs each quarter."])
        await retriever.index_document("doc-a", original)
        first_call_count = len(embed.calls)
        restarted = HybridRetriever(database, embed)
        await restarted.index_document("doc-a", original)
        assert len(embed.calls) == first_call_count
        updated = _document(["Automobile maintenance occurs every month."])
        await restarted.index_document("doc-a", updated)
        assert len(embed.calls) == first_call_count + 1
        assert "every month" in (await restarted.retrieve("doc-a", updated, "car"))[0].text

    asyncio.run(scenario())


def test_document_deletion_removes_persisted_chunk_content_and_vectors(tmp_path) -> None:
    async def scenario() -> None:
        database = tmp_path / "index.sqlite3"
        retriever = HybridRetriever(database, TinyEmbedder())
        document = _document(["Automobile maintenance evidence."])
        await retriever.index_document("doc-a", document)
        retriever.delete_document("doc-a")
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0

    asyncio.run(scenario())


def test_reranker_changes_order_and_invalid_or_unavailable_reranker_falls_back(tmp_path) -> None:
    async def scenario() -> None:
        document = _document(
            [
                "The car was inspected in the workshop.",
                "The vehicle maintenance schedule was updated.",
            ]
        )

        async def reverse(_query, candidates):
            return [item.evidence_id for item in reversed(candidates[:2])]

        ranked = await HybridRetriever(
            tmp_path / "rerank.sqlite3", TinyEmbedder(), reranker=reverse
        ).retrieve("doc-a", document, "car")
        assert ranked[0].evidence_id == "doc-a:p2:c0"

        async def unavailable(_query, _candidates):
            raise RuntimeError("reranker unavailable")

        fallback = await HybridRetriever(
            tmp_path / "fallback.sqlite3", TinyEmbedder(), reranker=unavailable
        ).retrieve("doc-a", document, "car")
        assert fallback[0].evidence_id == "doc-a:p1:c0"

    asyncio.run(scenario())


def test_embedding_failure_keeps_bm25_fallback(tmp_path) -> None:
    async def scenario() -> None:
        async def unavailable(_texts):
            raise RuntimeError("embedding model unavailable")

        retriever = HybridRetriever(tmp_path / "fallback.sqlite3", unavailable)
        evidence = await retriever.retrieve(
            "doc-a", _document(["Pump A inspection interval is 30 days."]), "Pump A interval"
        )
        assert evidence[0].evidence_id == "doc-a:p1:c0"
        assert "30 days" in evidence[0].text

    asyncio.run(scenario())
