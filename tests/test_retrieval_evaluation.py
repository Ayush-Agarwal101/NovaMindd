from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

from core.document_ai.pdf import ParsedPDF, ParsedPage
from core.retrieval.hybrid import RRF_K, HybridRetriever
from core.retrieval.search import Evidence
from core.retrieval.search import retrieve as retrieve_bm25
from core.retrieval.search import retrieve_many as retrieve_many_bm25


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    category: str
    query: str
    document_ids: tuple[str, ...]
    relevant_ids: dict[str, int]  # evidence_id -> graded relevance (1 or 2)


# Deterministic concept dictionary for offline semantic evaluation without external models.
_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("heat", "thermal", "hot", "temperature", "exhaustion", "stress", "cooling", "chiller", "hydration"),
    ("pump", "flow", "circulation", "manifold", "coolant", "cavitation", "pressure", "bar"),
    ("valve", "actuator", "calibration", "calibrate", "interlock", "pt100", "sensor", "probe"),
    ("maintenance", "inspection", "schedule", "quarterly", "audit", "checklist", "ledger"),
    ("worker", "staff", "operator", "shift", "safety", "ppe", "breaks", "rest"),
    ("power", "outage", "interruption", "backup", "generator", "ups", "battery"),
    ("date", "2025", "march", "quarterly", "deadline", "schedule", "annual"),
    ("table", "limit", "threshold", "metric", "tolerance", "spec", "specification"),
)


class DeterministicConceptEmbedder:
    """Offline semantic embedder mapping domain synonyms to shared concept dimensions."""

    async def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.casefold()
            vec = [0.0] * len(_CONCEPT_GROUPS)
            for idx, terms in enumerate(_CONCEPT_GROUPS):
                hits = sum(1 for term in terms if term in lowered)
                vec[idx] = float(hits)
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            else:
                vec[0] = 1e-6
            vectors.append(vec)
        return vectors


async def _deterministic_reranker(query: str, candidates: list[Evidence]) -> list[str]:
    """Deterministic reranker boosting exact phrase/number matches and section alignment."""
    q_tokens = {tok.strip(".,?!:;()[]").casefold() for tok in query.split() if len(tok) > 1}
    scored: list[tuple[float, str]] = []
    for item in candidates:
        haystack = f"{item.section or ''} {item.text}".casefold()
        overlap = sum(1.0 for tok in q_tokens if tok in haystack)
        numeric_hits = sum(1.5 for tok in q_tokens if any(ch.isdigit() for ch in tok) and tok in haystack)
        scored.append((overlap + numeric_hits + item.score, item.evidence_id))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [eid for _, eid in scored]


def recall_at_k(ranked_ids: list[str], relevant_ids: dict[str, int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for eid in ranked_ids[:k] if eid in relevant_ids)
    return hits / len(relevant_ids)


def mrr_at_k(ranked_ids: list[str], relevant_ids: dict[str, int], k: int) -> float:
    for rank, eid in enumerate(ranked_ids[:k], start=1):
        if eid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[str], relevant_ids: dict[str, int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for rank, eid in enumerate(ranked_ids[:k], start=1):
        rel = relevant_ids.get(eid, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)
    ideal_rels = sorted(relevant_ids.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def _build_eval_corpus() -> tuple[dict[str, ParsedPDF], list[EvalCase]]:
    doc_ops = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(
                1,
                "## 1.1 Thermal Interlocks\n"
                "Calibrate PT100 thermal interlock probes every 90 days. "
                "Log serial numbers in the local inspection ledger.",
            ),
            ParsedPage(
                2,
                "## 1.2 Worker Safety\n"
                "Thermal stress mitigation requires scheduled hydration breaks and shaded rest zones "
                "during peak afternoon shifts.\n\n"
                "## 1.3 Power Continuity\n"
                "Backup generator cutover must complete within 15 seconds during grid outages.",
            ),
            ParsedPage(
                3,
                "## 2.1 Operating Limits Table\n"
                "| Parameter | Limit | Effective Date |\n"
                "| Primary Pump Pressure | 42.5 bar | 2025-03-15 |\n"
                "| Bearing Vibration | 2.1 mm/s | 2025-03-15 |",
            ),
        ),
    )
    doc_maint = ParsedPDF(
        page_count=2,
        pages=(
            ParsedPage(
                1,
                "## 1. Cooling Tower Maintenance\n"
                "Inspect cooling tower fan blades and basin strainers before summer.\n\n"
                "## 2. Chiller Overhaul\n"
                "Schedule annual chiller compressor overhaul for 2025-04-01.",
            ),
            ParsedPage(
                2,
                "Verify secondary coolant manifold isolation valves close cleanly without cavitation.",
            ),
        ),
    )
    corpus = {"doc-ops": doc_ops, "doc-maint": doc_maint}
    cases = [
        EvalCase(
            case_id="kw_pt100",
            category="exact_keyword",
            query="PT100 thermal interlock calibration",
            document_ids=("doc-ops",),
            relevant_ids={"doc-ops:p1:c0": 2},
        ),
        EvalCase(
            case_id="sem_heat_exhaustion",
            category="semantic_paraphrase",
            query="how to prevent employee heat exhaustion",
            document_ids=("doc-ops",),
            relevant_ids={"doc-ops:p2:c0": 2},
        ),
        EvalCase(
            case_id="num_table_limit",
            category="numbers_dates_tables",
            query="42.5 bar limit 2025-03-15",
            document_ids=("doc-ops",),
            relevant_ids={"doc-ops:p3:c0": 2},
        ),
        EvalCase(
            case_id="cross_section_ops",
            category="cross_section",
            query="backup power outage and cooling tower maintenance",
            document_ids=("doc-ops", "doc-maint"),
            relevant_ids={"doc-ops:p2:c0": 2, "doc-maint:p1:c0": 2},
        ),
        EvalCase(
            case_id="multi_doc_cavitation",
            category="multi_document",
            query="chiller overhaul 2025-04-01 and manifold cavitation",
            document_ids=("doc-ops", "doc-maint"),
            relevant_ids={"doc-maint:p1:c0": 2, "doc-maint:p2:c0": 1},
        ),
    ]
    return corpus, cases


def test_evaluate_bm25_vs_hybrid_vs_reranker(tmp_path) -> None:
    async def run_eval() -> None:
        corpus, cases = _build_eval_corpus()
        embedder = DeterministicConceptEmbedder()
        hybrid_no_rerank = HybridRetriever(tmp_path / "hybrid.sqlite3", embedder)
        hybrid_reranked = HybridRetriever(
            tmp_path / "rerank.sqlite3", embedder, reranker=_deterministic_reranker
        )
        for doc_id, doc in corpus.items():
            await hybrid_no_rerank.index_document(doc_id, doc)
            await hybrid_reranked.index_document(doc_id, doc)

        metrics: dict[str, dict[str, list[float]]] = {
            "bm25_concat": {"recall": [], "mrr": [], "ndcg": []},
            "bm25_global": {"recall": [], "mrr": [], "ndcg": []},
            "hybrid_concat": {"recall": [], "mrr": [], "ndcg": []},
            "hybrid_global": {"recall": [], "mrr": [], "ndcg": []},
            "hybrid_rerank_global": {"recall": [], "mrr": [], "ndcg": []},
        }

        for case in cases:
            docs = [(doc_id, corpus[doc_id]) for doc_id in case.document_ids]
            bm25_concat_ids = [
                e.evidence_id
                for doc_id in case.document_ids
                for e in retrieve_bm25(doc_id, corpus[doc_id], case.query, limit=6)
            ]
            bm25_global_ids = [
                e.evidence_id for e in retrieve_many_bm25(docs, case.query, limit=6)
            ]
            hyb_concat_ids = [
                e.evidence_id
                for doc_id in case.document_ids
                for e in await hybrid_no_rerank.retrieve(doc_id, corpus[doc_id], case.query, limit=6)
            ]
            hyb_global_ids = [
                e.evidence_id
                for e in await hybrid_no_rerank.retrieve_many(docs, case.query, limit=6)
            ]
            rerank_global_ids = [
                e.evidence_id
                for e in await hybrid_reranked.retrieve_many(docs, case.query, limit=6)
            ]

            for name, ranked in (
                ("bm25_concat", bm25_concat_ids),
                ("bm25_global", bm25_global_ids),
                ("hybrid_concat", hyb_concat_ids),
                ("hybrid_global", hyb_global_ids),
                ("hybrid_rerank_global", rerank_global_ids),
            ):
                metrics[name]["recall"].append(recall_at_k(ranked, case.relevant_ids, 3))
                metrics[name]["mrr"].append(mrr_at_k(ranked, case.relevant_ids, 3))
                metrics[name]["ndcg"].append(ndcg_at_k(ranked, case.relevant_ids, 3))

        avg = {
            mode: {m: sum(vals) / len(vals) for m, vals in m_dict.items()}
            for mode, m_dict in metrics.items()
        }
        # Global hybrid retrieval must outperform concatenated per-doc and BM25-only
        assert avg["hybrid_global"]["recall"] >= avg["bm25_global"]["recall"]
        assert avg["hybrid_global"]["mrr"] >= avg["hybrid_concat"]["mrr"]
        assert avg["hybrid_global"]["ndcg"] >= avg["hybrid_concat"]["ndcg"]
        assert avg["hybrid_rerank_global"]["mrr"] >= avg["hybrid_concat"]["mrr"]
        # Semantic paraphrase case must be rescued by hybrid even when BM25 scores 0
        sem_case = cases[1]
        bm25_sem = retrieve_bm25("doc-ops", corpus["doc-ops"], sem_case.query, limit=3)
        hyb_sem_res = await hybrid_no_rerank.retrieve("doc-ops", corpus["doc-ops"], sem_case.query, limit=3)
        assert bm25_sem == []
        assert any(hit.evidence_id == "doc-ops:p2:c0" for hit in hyb_sem_res)

    asyncio.run(run_eval())


def test_small_max_chars_does_not_starve_reranker_candidate_pool(tmp_path) -> None:
    async def scenario() -> None:
        doc = ParsedPDF(
            page_count=2,
            pages=(
                ParsedPage(1, "Pump manifold baseline pressure check. " * 10),
                ParsedPage(2, "Pump manifold critical cavitation threshold 42 bar."),
            ),
        )
        seen_candidates: list[str] = []

        async def capture_reranker(query: str, candidates: list[Evidence]) -> list[str]:
            seen_candidates.extend(c.evidence_id for c in candidates)
            return [c.evidence_id for c in reversed(candidates)]

        retriever = HybridRetriever(
            tmp_path / "pool.sqlite3",
            DeterministicConceptEmbedder(),
            reranker=capture_reranker,
        )
        await retriever.index_document("doc-pool", doc)
        results = await retriever.retrieve("doc-pool", doc, "pump manifold", limit=2, max_chars=80)
        # Reranker must see both page candidates even when max_chars=80 is smaller than page 1's chunk
        assert set(seen_candidates) == {"doc-pool:p1:c0", "doc-pool:p2:c0"}
        assert sum(len(item.text) for item in results) <= 80

    asyncio.run(scenario())


def test_cross_page_section_heading_indexed_for_bm25_with_provenance() -> None:
    doc = ParsedPDF(
        page_count=2,
        pages=(
            ParsedPage(1, "## 2. Chiller Overhaul\nInspect compressor mounts."),
            ParsedPage(2, "Verify secondary coolant manifold isolation valves close cleanly."),
        ),
    )
    hits = retrieve_bm25("doc-sec", doc, "chiller overhaul manifold", limit=2)
    assert any(hit.evidence_id == "doc-sec:p2:c0" for hit in hits)
    p2_hit = next(hit for hit in hits if hit.evidence_id == "doc-sec:p2:c0")
    assert p2_hit.page_number == 2
    assert p2_hit.section == "2. Chiller Overhaul"
    assert p2_hit.text.startswith("Verify secondary coolant manifold")


def test_global_multi_doc_rrf_reranking_scores_limits_and_fallback(tmp_path) -> None:
    async def scenario() -> None:
        corpus, _ = _build_eval_corpus()
        docs = [("doc-ops", corpus["doc-ops"]), ("doc-maint", corpus["doc-maint"])]
        embedder = DeterministicConceptEmbedder()

        # 1) Global RRF resolves cross-doc inversion (doc-maint:p1:c0 beats weak doc-ops:p3:c0)
        global_hyb = HybridRetriever(tmp_path / "global.sqlite3", embedder)
        results = await global_hyb.retrieve_many(
            docs, "chiller overhaul 2025-04-01 and manifold cavitation", limit=3
        )
        assert results[0].document_id == "doc-maint"
        assert results[0].evidence_id == "doc-maint:p1:c0"
        assert results[0].section == "1. Cooling Tower Maintenance"
        assert results[0].page_number == 1
        assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)

        # 2) Duplicate document entries do not duplicate evidence IDs
        dup_results = await global_hyb.retrieve_many(
            [docs[0], docs[0], docs[1]], "chiller overhaul 2025-04-01", limit=4
        )
        assert len({r.evidence_id for r in dup_results}) == len(dup_results)

        # 3) Reranker updates scores monotonically to reflect final order, and limits apply globally
        async def reverse_rerank(query: str, candidates: list[Evidence]) -> list[str]:
            return [c.evidence_id for c in reversed(candidates)]

        reranked = HybridRetriever(tmp_path / "reranked.sqlite3", embedder, reranker=reverse_rerank)
        rerank_res = await reranked.retrieve_many(
            docs, "backup power outage and cooling tower maintenance", limit=2, max_chars=240
        )
        assert len(rerank_res) <= 2
        assert sum(len(r.text) for r in rerank_res) <= 240
        assert rerank_res[0].score == 1.0 / (RRF_K + 1)
        if len(rerank_res) > 1:
            assert rerank_res[0].score > rerank_res[1].score

        # 4) Single-doc backward compatibility
        single_old = await global_hyb.retrieve("doc-ops", corpus["doc-ops"], "PT100 thermal", limit=2)
        single_new = await global_hyb.retrieve_many([("doc-ops", corpus["doc-ops"])], "PT100 thermal", limit=2)
        assert single_old == single_new

        # 5) Missing embedder falls back cleanly to global BM25
        bm25_only_hyb = HybridRetriever(tmp_path / "no_embed.sqlite3", None)
        fallback_res = await bm25_only_hyb.retrieve_many(
            docs, "backup power outage and cooling tower maintenance", limit=2
        )
        direct_bm25 = retrieve_many_bm25(
            docs, "backup power outage and cooling tower maintenance", limit=2
        )
        assert fallback_res == direct_bm25

    asyncio.run(scenario())
