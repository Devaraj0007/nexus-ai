"""Semantic knowledge store — the retrieval half of RAG.

What lives here is *knowledge*: Nexus's own documentation, project files the
user explicitly handed over, approved reference material. What does **not**
live here is task state (`short_term`), conversation (`conversation`) or
history (`task_history`). Keeping them apart is what makes the trust rules in
`memory.trust` enforceable — a knowledge chunk can never be mistaken for
something the runtime observed.

Embeddings sit behind a provider interface with two implementations:

* **NVIDIA** — the real embedding endpoint, used when an API key is configured.
* **Lexical** — a deterministic hashed bag-of-words vector, pure Python.

The lexical provider is not a stub. It is a genuine (if blunt) retriever that
keeps the whole feature working with no key and no network, in the same spirit
as the deterministic planner fast path. Which one produced a vector is recorded
with it, and a chunk embedded by a different provider is ignored at search time
rather than silently compared against an incompatible space.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import threading
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.config import settings
from memory.integrity import stamp, verify
from memory.trust import Origin, TrustLevel, enforce_write

log = logging.getLogger("nexus.memory.semantic")

#: Chunking. Large enough to hold a whole idea, small enough that a hit is
#: specific rather than "somewhere in this page".
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 40

LEXICAL_DIMENSIONS = 512

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")
_PARAGRAPH = re.compile(r"\n\s*\n")


def tokenise(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    *,
    size: int = CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split on paragraph boundaries, packing up to `size` characters.

    Paragraph-aware first because a chunk that ends mid-sentence retrieves
    badly; a hard character window is only used for a paragraph that is itself
    longer than the budget.
    """
    cleaned = (text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    pieces: list[str] = []
    for paragraph in _PARAGRAPH.split(cleaned):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            pieces.append(paragraph)
            continue
        step = max(1, size - overlap)
        for start in range(0, len(paragraph), step):
            window = paragraph[start : start + size].strip()
            if window:
                pieces.append(window)
            if start + size >= len(paragraph):
                break

    # Pack small paragraphs together so a one-line heading is not its own chunk.
    packed: list[str] = []
    buffer = ""
    for piece in pieces:
        if not buffer:
            buffer = piece
        elif len(buffer) + len(piece) + 2 <= size:
            buffer = f"{buffer}\n\n{piece}"
        else:
            packed.append(buffer)
            buffer = piece
    if buffer:
        packed.append(buffer)

    return [c for c in packed if len(c) >= MIN_CHUNK_CHARS] or (
        [cleaned[:size]] if len(cleaned) >= MIN_CHUNK_CHARS else []
    )


# ---------------------------------------------------------------------------
# Embedding providers
# ---------------------------------------------------------------------------


class EmbeddingProvider(ABC):
    name: str = "abstract"
    dimensions: int = 0

    #: Similarity below which a hit is noise *for this provider*. Cosine is not
    #: comparable across embedding spaces — a dense model calls 0.45 unrelated
    #: while shared-vocabulary lexical overlap rarely exceeds it — so the floor
    #: belongs to the provider, not to one global setting.
    min_score: float = 0.3

    @property
    def identity(self) -> str:
        """Vectors are only comparable within one identity."""
        return f"{self.name}:{self.dimensions}"

    @abstractmethod
    async def embed(self, texts: list[str], *, kind: str = "passage") -> list[list[float]]:
        """Embed a batch. `kind` is "passage" (stored) or "query" (searched)."""


def _normalise_vector(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0:
        return values
    return [v / norm for v in values]


class LexicalEmbeddings(EmbeddingProvider):
    """Hashed bag-of-words with sublinear term frequency, L2-normalised.

    No model, no network, no state to keep in sync — the same text always maps
    to the same vector, so a store built offline stays valid. It matches on
    shared vocabulary only: good for "which page mentions the policy engine",
    useless for paraphrase. That limit is reported honestly by `stats()`.
    """

    name = "lexical"
    dimensions = LEXICAL_DIMENSIONS
    #: Two texts about the same subject share maybe a fifth of their hashed
    #: vocabulary; anything under this is a coincidental token or two.
    min_score = 0.22

    def _vector(self, text: str) -> list[float]:
        counts: dict[int, float] = {}
        for token in tokenise(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest, "big") % self.dimensions
            counts[bucket] = counts.get(bucket, 0.0) + 1.0

        vector = [0.0] * self.dimensions
        for bucket, count in counts.items():
            vector[bucket] = 1.0 + math.log(count)
        return _normalise_vector(vector)

    async def embed(self, texts: list[str], *, kind: str = "passage") -> list[list[float]]:
        return [self._vector(t) for t in texts]


class NvidiaEmbeddings(EmbeddingProvider):
    """The configured NVIDIA embedding model."""

    name = "nvidia"
    #: Measured against nv-embedqa-e5-v5: a paraphrased question that shares
    #: almost no vocabulary with its answer scores ~0.47, while unrelated text
    #: sits ~0.13. The floor goes below the former with room to spare rather
    #: than halfway between — a missed answer is a worse failure here than an
    #: extra paragraph of context, and the gap to genuine noise is wide.
    min_score = 0.40

    def __init__(self) -> None:
        self._dimensions = 0

    @property
    def dimensions(self) -> int:  # type: ignore[override]
        return self._dimensions

    @property
    def identity(self) -> str:
        return f"{self.name}:{settings.nvidia_embed_model}"

    async def embed(self, texts: list[str], *, kind: str = "passage") -> list[list[float]]:
        from ai.nvidia_client import get_ai

        vectors = await get_ai().embed(texts, kind=kind)
        if vectors and not self._dimensions:
            self._dimensions = len(vectors[0])
        return [_normalise_vector(v) for v in vectors]


_embedder: EmbeddingProvider | None = None


def get_embedder() -> EmbeddingProvider:
    """The active embedding provider. Cached."""
    global _embedder
    if _embedder is None:
        _embedder = (
            NvidiaEmbeddings()
            if settings.ai_configured and settings.rag_embeddings_remote
            else LexicalEmbeddings()
        )
    return _embedder


def reset_embedder() -> None:
    """Drop the cached provider (settings changes, tests)."""
    global _embedder
    _embedder = None


def cosine(a: list[float], b: list[float]) -> float:
    """Both operands are stored normalised, so this is a dot product."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    vector: list[float] = field(default_factory=list)
    source: str = ""
    title: str = ""
    trust: TrustLevel = TrustLevel.USER_APPROVED
    embedder: str = ""
    added_at: str = ""

    def to_dict(self, *, include_vector: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "source": self.source,
            "title": self.title,
            "trust": self.trust.value,
            "embedder": self.embedder,
            "added_at": self.added_at,
        }
        if include_vector:
            payload["vector"] = [round(v, 6) for v in self.vector]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        try:
            trust = TrustLevel(str(data.get("trust", TrustLevel.USER_APPROVED.value)))
        except ValueError:
            trust = TrustLevel.EXTERNAL
        return cls(
            chunk_id=str(data.get("chunk_id", "")),
            doc_id=str(data.get("doc_id", "")),
            text=str(data.get("text", "")),
            vector=[float(v) for v in data.get("vector", [])],
            source=str(data.get("source", "")),
            title=str(data.get("title", "")),
            trust=trust,
            embedder=str(data.get("embedder", "")),
            added_at=str(data.get("added_at", "")),
        )


@dataclass
class Hit:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "text": self.chunk.text,
            "source": self.chunk.source,
            "title": self.chunk.title,
            "trust": self.chunk.trust.value,
            "doc_id": self.chunk.doc_id,
        }


class SemanticMemory:
    """Chunked, embedded, trust-labelled knowledge on disk."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def path(self) -> Path:
        return settings.memory_dir / "knowledge.jsonl"

    # -- persistence ----------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.exists():
            return
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not verify(entry):
                        log.warning(
                            "knowledge chunk %s failed its integrity check; ignoring",
                            entry.get("chunk_id"),
                        )
                        continue
                    self._chunks.append(Chunk.from_dict(entry))
        except OSError as exc:
            log.warning("could not load knowledge store: %s", exc)

    def _append(self, chunks: Iterable[Chunk]) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                for chunk in chunks:
                    fh.write(
                        json.dumps(stamp(chunk.to_dict()), ensure_ascii=False) + "\n"
                    )
        except OSError as exc:
            log.warning("could not persist knowledge chunks: %s", exc)

    def _rewrite(self) -> None:
        """Rewrite the whole file — used by forget/clear only."""
        try:
            with self.path.open("w", encoding="utf-8") as fh:
                for chunk in self._chunks:
                    fh.write(
                        json.dumps(stamp(chunk.to_dict()), ensure_ascii=False) + "\n"
                    )
        except OSError as exc:
            log.warning("could not rewrite knowledge store: %s", exc)

    # -- writing --------------------------------------------------------
    async def ingest(
        self,
        text: str,
        *,
        source: str,
        title: str = "",
        trust: TrustLevel = TrustLevel.USER_APPROVED,
        origin: Origin = Origin.USER,
    ) -> dict[str, Any]:
        """Chunk, embed and store a document. Raises `WriteRejected` if the
        write policy refuses it."""
        self._ensure_loaded()
        enforce_write(level=trust, origin=origin, content=text, what=f"knowledge:{source}")

        pieces = chunk_text(text)
        if not pieces:
            return {"doc_id": "", "chunks": 0, "source": source, "reason": "nothing to index"}

        embedder = get_embedder()
        vectors = await embedder.embed(pieces, kind="passage")
        if len(vectors) != len(pieces):
            raise RuntimeError(
                f"embedder returned {len(vectors)} vectors for {len(pieces)} chunks"
            )

        doc_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        created = [
            Chunk(
                chunk_id=f"{doc_id}-{i}",
                doc_id=doc_id,
                text=piece,
                vector=vector,
                source=source[:300],
                title=(title or source)[:200],
                trust=trust,
                embedder=embedder.identity,
                added_at=now,
            )
            for i, (piece, vector) in enumerate(zip(pieces, vectors))
        ]

        with self._lock:
            self._chunks.extend(created)
            self._append(created)

        log.info("indexed %d chunks from %s (%s)", len(created), source, trust.value)
        return {
            "doc_id": doc_id,
            "chunks": len(created),
            "source": source,
            "title": title or source,
            "trust": trust.value,
            "embedder": embedder.identity,
        }

    async def ingest_path(
        self,
        path: str | Path,
        *,
        trust: TrustLevel = TrustLevel.USER_APPROVED,
        origin: Origin = Origin.USER,
    ) -> dict[str, Any]:
        """Index a local text file the user has approved.

        Path confinement is the filesystem layer's job, not a second
        implementation here: `assert_readable` is the same check the read_file
        tool runs, so an ingest can never reach somewhere a read could not.
        """
        from automation.filesystem import assert_readable

        resolved = assert_readable(Path(path).expanduser())
        text = await asyncio.to_thread(resolved.read_text, encoding="utf-8", errors="replace")
        return await self.ingest(
            text, source=str(resolved), title=resolved.name, trust=trust, origin=origin
        )

    # -- reading --------------------------------------------------------
    async def search(
        self,
        query: str,
        *,
        limit: int = 4,
        min_score: float | None = None,
    ) -> list[Hit]:
        """Rank stored chunks against `query`. Empty when nothing clears the bar."""
        self._ensure_loaded()
        if not query.strip():
            return []
        with self._lock:
            candidates = list(self._chunks)
        if not candidates:
            return []

        embedder = get_embedder()
        identity = embedder.identity
        comparable = [c for c in candidates if c.embedder == identity]
        if not comparable:
            log.info(
                "knowledge store holds no chunks embedded by %s; re-ingest to search them",
                identity,
            )
            return []

        vectors = await embedder.embed([query], kind="query")
        if not vectors:
            return []
        query_vector = vectors[0]

        # An explicit argument wins, then an operator override, then the
        # provider's own floor. `rag_min_score` defaults to 0 = "not set".
        floor = min_score
        if floor is None:
            floor = settings.rag_min_score or embedder.min_score
        hits = [Hit(chunk=c, score=cosine(query_vector, c.vector)) for c in comparable]
        hits = [h for h in hits if h.score >= floor]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(1, limit)]

    def documents(self) -> list[dict[str, Any]]:
        """One row per ingested document."""
        self._ensure_loaded()
        with self._lock:
            chunks = list(self._chunks)
        docs: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            row = docs.setdefault(
                chunk.doc_id,
                {
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "trust": chunk.trust.value,
                    "embedder": chunk.embedder,
                    "added_at": chunk.added_at,
                    "chunks": 0,
                    "chars": 0,
                },
            )
            row["chunks"] += 1
            row["chars"] += len(chunk.text)
        return sorted(docs.values(), key=lambda r: r["added_at"], reverse=True)

    def stats(self) -> dict[str, Any]:
        self._ensure_loaded()
        embedder = get_embedder()
        with self._lock:
            chunks = list(self._chunks)
        stale = [c for c in chunks if c.embedder != embedder.identity]
        return {
            "documents": len({c.doc_id for c in chunks}),
            "chunks": len(chunks),
            "searchable": len(chunks) - len(stale),
            "stale": len(stale),
            "embedder": embedder.identity,
            "remote_embeddings": isinstance(embedder, NvidiaEmbeddings),
            "enabled": settings.rag_enabled,
            "path": str(self.path),
        }

    def forget(self, doc_id: str) -> int:
        """Remove a document. Returns the number of chunks dropped."""
        self._ensure_loaded()
        with self._lock:
            before = len(self._chunks)
            self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
            removed = before - len(self._chunks)
            if removed:
                self._rewrite()
        return removed

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._loaded = True
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


semantic_memory = SemanticMemory()
