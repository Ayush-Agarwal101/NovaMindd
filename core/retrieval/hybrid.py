"""Persistent local hybrid retrieval for page-attributed document chunks."""

from __future__ import annotations

import array
import asyncio
import hashlib
import math
import os
import sqlite3
import stat
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from core.document_ai.pdf import ParsedPDF
from core.retrieval.search import (
    MAX_EVIDENCE_CHARS,
    MAX_EVIDENCE_ITEMS,
    Evidence,
    _Chunk,
    make_chunks,
    truncate_at_boundary,
)
from core.retrieval.search import retrieve_many as retrieve_many_lexical

EMBED_BATCH_SIZE = 32
RRF_K = 60
EmbeddingFunction = Callable[[Sequence[str]], Awaitable[Sequence[Sequence[float]]]]
RerankerFunction = Callable[[str, Sequence[Evidence]], Awaitable[Sequence[str]]]


class HybridRetriever:
    """Combine the existing BM25 ranker with local cosine search and optional reranking."""

    def __init__(
        self,
        database: Path,
        embed: EmbeddingFunction | None,
        *,
        reranker: RerankerFunction | None = None,
        candidate_limit: int = 16,
    ) -> None:
        if not 1 <= candidate_limit <= 32:
            raise ValueError("Hybrid retrieval candidate limit must be between 1 and 32")
        self.database = database
        self.embed = embed
        self.reranker = reranker
        self.candidate_limit = candidate_limit
        self._lock = asyncio.Lock()

    async def index_document(self, document_id: str, document: ParsedPDF) -> None:
        """Persist chunks and embed only new or changed chunk text."""
        if self.embed is None:
            return
        async with self._lock:
            try:
                await self._index_document_locked(document_id, document)
            except Exception:
                # Indexing is an optimization; upload itself remains available for BM25.
                pass

    async def _index_document_locked(self, document_id: str, document: ParsedPDF) -> None:
        if self.embed is None:
            return
        chunks = make_chunks(document_id, document)
        rows = {chunk.evidence_id: _chunk_digest(chunk.text) for chunk in chunks}
        with self._connection() as connection:
            existing = {
                evidence_id: (content_hash, embedding)
                for evidence_id, content_hash, embedding in connection.execute(
                    "SELECT evidence_id, content_hash, embedding FROM chunks "
                    "WHERE document_id = ?",
                    (document_id,),
                )
            }
            stale = set(existing) - set(rows)
            connection.executemany(
                "DELETE FROM chunks WHERE document_id = ? AND evidence_id = ?",
                [(document_id, evidence_id) for evidence_id in stale],
            )
            changed = [
                chunk
                for chunk in chunks
                if (
                    existing.get(chunk.evidence_id, (None, None))[0] != rows[chunk.evidence_id]
                    or existing.get(chunk.evidence_id, (None, None))[1] is None
                )
            ]
            for chunk in changed:
                connection.execute(
                    "INSERT INTO chunks(document_id, evidence_id, page_number, text, section, "
                    "content_hash, embedding) VALUES(?, ?, ?, ?, ?, ?, NULL) "
                    "ON CONFLICT(document_id, evidence_id) DO UPDATE SET "
                    "page_number=excluded.page_number, text=excluded.text, "
                    "section=excluded.section, content_hash=excluded.content_hash, embedding=NULL",
                    (
                        document_id,
                        chunk.evidence_id,
                        chunk.page_number,
                        chunk.text,
                        chunk.section,
                        rows[chunk.evidence_id],
                    ),
                )
        for offset in range(0, len(changed), EMBED_BATCH_SIZE):
            batch = changed[offset : offset + EMBED_BATCH_SIZE]
            try:
                vectors = await self.embed([chunk.text for chunk in batch])
                _validate_vectors(vectors, len(batch))
            except Exception:
                # A missing model or failed embedding leaves lexical retrieval usable.
                break
            with self._connection() as connection:
                connection.executemany(
                    "UPDATE chunks SET embedding = ? WHERE document_id = ? "
                    "AND evidence_id = ? AND content_hash = ?",
                    [
                        (
                            _pack_vector(vector),
                            document_id,
                            chunk.evidence_id,
                            rows[chunk.evidence_id],
                        )
                        for chunk, vector in zip(batch, vectors, strict=True)
                    ],
                )

    async def retrieve(
        self,
        document_id: str,
        document: ParsedPDF,
        query: str,
        *,
        limit: int = MAX_EVIDENCE_ITEMS,
        max_chars: int = MAX_EVIDENCE_CHARS,
    ) -> list[Evidence]:
        return await self.retrieve_many(
            [(document_id, document)],
            query,
            limit=limit,
            max_chars=max_chars,
        )

    async def retrieve_many(
        self,
        documents: Sequence[tuple[str, ParsedPDF]],
        query: str,
        *,
        limit: int = MAX_EVIDENCE_ITEMS,
        max_chars: int = MAX_EVIDENCE_CHARS,
    ) -> list[Evidence]:
        if not documents or not 1 <= limit <= MAX_EVIDENCE_ITEMS or max_chars < 1:
            raise ValueError("Hybrid retrieval result limits are invalid")
        unique_docs: list[tuple[str, ParsedPDF]] = []
        seen_docs: set[str] = set()
        for doc_id, doc in documents:
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                unique_docs.append((doc_id, doc))

        async with self._lock:
            for doc_id, doc in unique_docs:
                try:
                    await self._index_document_locked(doc_id, doc)
                except Exception:
                    # The original BM25 implementation remains available if local index I/O fails.
                    pass
            lexical = retrieve_many_lexical(
                unique_docs,
                query,
                limit=self.candidate_limit,
                max_chars=max(max_chars, MAX_EVIDENCE_CHARS),
            )
            by_id: dict[str, _Chunk] = {}
            for doc_id, doc in unique_docs:
                for chunk in make_chunks(doc_id, doc):
                    by_id[chunk.evidence_id] = chunk
            semantic: list[Evidence] = []
            if self.embed is not None:
                try:
                    query_vectors = await self.embed([query])
                    _validate_vectors(query_vectors, 1)
                    query_vector = query_vectors[0]
                    doc_ids = [doc_id for doc_id, _ in unique_docs]
                    placeholders = ",".join("?" for _ in doc_ids)
                    with self._connection() as connection:
                        rows = connection.execute(
                            f"SELECT document_id, evidence_id, page_number, text, section, embedding FROM chunks "
                            f"WHERE document_id IN ({placeholders}) AND embedding IS NOT NULL",
                            doc_ids,
                        ).fetchall()
                    scored = [
                        (score, doc_id, evidence_id, page_number, text, section)
                        for doc_id, evidence_id, page_number, text, section, packed in rows
                        if evidence_id in by_id
                        and (score := _cosine(query_vector, _unpack_vector(packed))) is not None
                        and score > 0
                    ]
                    scored.sort(key=lambda item: (-item[0], item[2]))
                    semantic = [
                        Evidence(
                            evidence_id=evidence_id,
                            document_id=doc_id,
                            page_number=page_number,
                            text=text,
                            score=score,
                            visual_id=by_id[evidence_id].visual_id,
                            section=section or by_id[evidence_id].section,
                        )
                        for score, doc_id, evidence_id, page_number, text, section in scored[
                            : self.candidate_limit
                        ]
                    ]
                except Exception:
                    semantic = []

            if not semantic:
                candidates = lexical
            else:
                candidates = _fuse_rankings(lexical, semantic, by_id, self.candidate_limit)
            if self.reranker is not None and candidates:
                try:
                    ranked_ids = await self.reranker(query, candidates)
                    if (
                        not isinstance(ranked_ids, Sequence)
                        or isinstance(ranked_ids, (str, bytes))
                        or any(not isinstance(item, str) for item in ranked_ids)
                        or not ranked_ids
                        or len(set(ranked_ids)) != len(ranked_ids)
                        or not set(ranked_ids).issubset(
                            {item.evidence_id for item in candidates}
                        )
                    ):
                        raise ValueError("Reranker returned invalid ranked IDs")
                    rank = {item: index for index, item in enumerate(ranked_ids)}
                    reordered = sorted(
                        candidates,
                        key=lambda item: (rank.get(item.evidence_id, len(rank)), -item.score),
                    )
                    candidates = [
                        Evidence(
                            evidence_id=item.evidence_id,
                            document_id=item.document_id,
                            page_number=item.page_number,
                            text=item.text,
                            score=1.0 / (RRF_K + position),
                            visual_id=item.visual_id,
                            section=item.section,
                        )
                        for position, item in enumerate(reordered, start=1)
                    ]
                except Exception:
                    # Ranking failure must not discard valid hybrid evidence.
                    pass

            results: list[Evidence] = []
            remaining = max_chars
            for item in candidates:
                if len(results) >= limit or remaining <= 0:
                    break
                excerpt = truncate_at_boundary(item.text, remaining)
                if not excerpt:
                    break
                results.append(
                    Evidence(
                        evidence_id=item.evidence_id,
                        document_id=item.document_id,
                        page_number=item.page_number,
                        text=excerpt,
                        score=item.score,
                        visual_id=item.visual_id,
                        section=item.section,
                    )
                )
                remaining -= len(excerpt)
            return results

    def delete_document(self, document_id: str) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM visual_analysis WHERE document_id = ?", (document_id,))

    def get_visual_analysis(self, document_id: str, cache_key: str) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT analysis FROM visual_analysis WHERE document_id = ? AND cache_key = ?",
                (document_id, cache_key),
            ).fetchone()
        return row[0] if row else None

    def cache_visual_analysis(self, document_id: str, visual_id: str, cache_key: str, analysis: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO visual_analysis(document_id, visual_id, cache_key, analysis) "
                "VALUES(?, ?, ?, ?) ON CONFLICT(document_id, cache_key) DO UPDATE SET "
                "visual_id=excluded.visual_id, analysis=excluded.analysis",
                (document_id, visual_id, cache_key, analysis),
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        self.database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        parent_metadata = self.database.parent.lstat()
        if stat.S_ISLNK(parent_metadata.st_mode) or not stat.S_ISDIR(parent_metadata.st_mode):
            raise RuntimeError("The local retrieval index directory must be private and local")
        os.chmod(self.database.parent, 0o700)
        try:
            database_metadata = self.database.lstat()
        except FileNotFoundError:
            database_metadata = None
        if database_metadata is not None and (
            stat.S_ISLNK(database_metadata.st_mode)
            or not stat.S_ISREG(database_metadata.st_mode)
            or database_metadata.st_uid != os.geteuid()
        ):
            raise RuntimeError("The local retrieval index cannot be a symlink")
        connection = sqlite3.connect(self.database, timeout=10)
        try:
            self.database.chmod(0o600)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS chunks ("
                "document_id TEXT NOT NULL, evidence_id TEXT NOT NULL, "
                "page_number INTEGER NOT NULL, text TEXT NOT NULL, "
                "section TEXT, content_hash TEXT NOT NULL, embedding BLOB, "
                "PRIMARY KEY(document_id, evidence_id))"
            )
            chunk_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if "section" not in chunk_columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN section TEXT")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS visual_analysis ("
                "document_id TEXT NOT NULL, visual_id TEXT NOT NULL, cache_key TEXT NOT NULL, "
                "analysis TEXT NOT NULL, PRIMARY KEY(document_id, cache_key))"
            )
            return connection
        except Exception:
            connection.close()
            raise


def _chunk_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_vectors(vectors: Sequence[Sequence[float]], expected: int) -> None:
    if len(vectors) != expected:
        raise ValueError("Embedding provider returned the wrong vector count")
    for vector in vectors:
        if not 1 <= len(vector) <= 8192 or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Embedding provider returned an invalid vector")


def _pack_vector(vector: Sequence[float]) -> bytes:
    values = array.array("f", vector)
    if values.itemsize != 4:
        raise ValueError("This platform cannot store float32 embeddings")
    return values.tobytes()


def _unpack_vector(value: bytes) -> tuple[float, ...]:
    values = array.array("f")
    values.frombytes(value)
    return tuple(values)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right):
        return None
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return None
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def _fuse_rankings(
    lexical: Sequence[Evidence],
    semantic: Sequence[Evidence],
    chunks: dict[str, _Chunk],
    limit: int,
) -> list[Evidence]:
    score_by_id: dict[str, float] = {}
    for ranking in (lexical, semantic):
        for rank, item in enumerate(ranking, start=1):
            score_by_id[item.evidence_id] = score_by_id.get(item.evidence_id, 0.0) + 1 / (
                RRF_K + rank
            )
    results: list[Evidence] = []
    for evidence_id, score in sorted(score_by_id.items(), key=lambda item: (-item[1], item[0]))[
        :limit
    ]:
        chunk = chunks[evidence_id]
        results.append(
            Evidence(
                evidence_id=evidence_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                text=chunk.text,
                score=score,
                visual_id=chunk.visual_id,
                section=chunk.section,
            )
        )
    return results
