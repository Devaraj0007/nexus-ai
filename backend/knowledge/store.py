"""The typed memory store (phase 18, steps 18.5, 18.6 and 18.7).

One store, holding `MemoryRecord`s of every type, with the operations the spec
requires an operator to have: view, edit, delete, disable, export.

Design notes worth stating:

**There is no invisible permanent memory.** Every write goes through `put`,
every record is listable, and `export` returns the whole contents in a form the
operator can read. A memory system whose contents cannot be enumerated is
indistinguishable from one that lies about what it knows.

**Retention is enforced on read, not only on sweep.** `records()` filters
expired rows out, and `sweep()` deletes them from disk. If the sweep never runs
— because the process is short-lived, because someone removed the call — the
expiry still holds, because the filter is on the read path.

**Disabling is not deleting, and both exist.** Disabling keeps the record and
takes it out of use; deleting removes it. Offering only one of those forces the
operator to destroy something they merely wanted to pause.

**Writes are rejected, never cleaned.** `MemoryRecord.validate` refuses a
record that carries a credential or an inferred sensitive attribute, and the
store lets that exception out rather than storing a sanitised version — a
partially-cleaned secret is still a secret.

Records are integrity-stamped with the same mechanism as the rest of memory, so
an edit made outside Nexus is noticed rather than adopted as its own past.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Iterable

from app.config import settings
from knowledge.models import (
    MemoryRecord,
    MemoryScope,
    MemoryType,
    Permission,
    Retention,
)
from memory.integrity import stamp, verify

log = logging.getLogger("nexus.knowledge.store")


class KnowledgeStore:
    """Typed, scoped, retained memory the operator controls."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, MemoryRecord] = {}
        self._loaded_from: Path | None = None

    # -- persistence ----------------------------------------------------
    @property
    def path(self) -> Path:
        directory = settings.memory_dir / "knowledge"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "records.jsonl"

    def _ensure_loaded(self) -> None:
        """Load once per data directory.

        Keyed on the path rather than a boolean so a test that repoints
        `DATA_DIR` gets that directory's records instead of the ones already in
        memory — the alternative is a cache that silently spans two stores.
        """
        path = self.path
        if self._loaded_from == path:
            return
        with self._lock:
            self._records = {}
            self._loaded_from = path
            if not path.is_file():
                return
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not verify(payload):
                        log.warning("dropping a tampered knowledge record")
                        continue
                    record = MemoryRecord.from_dict(payload)
                    # SESSION records do not survive a restart, by definition.
                    if record.retention is Retention.SESSION:
                        continue
                    self._records[record.record_id] = record
            except OSError as exc:
                log.warning("could not read knowledge records: %s", exc)

    def _flush(self) -> None:
        with self._lock:
            durable = [
                r for r in self._records.values() if r.retention is not Retention.SESSION
            ]
            try:
                self.path.write_text(
                    "\n".join(
                        json.dumps(stamp(r.to_dict()), ensure_ascii=False, default=str)
                        for r in durable
                    )
                    + ("\n" if durable else ""),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("could not write knowledge records: %s", exc)

    # -- writing --------------------------------------------------------
    def put(self, record: MemoryRecord) -> MemoryRecord:
        """Store or update one record. Raises `MemoryRejected` if refused."""
        record.validate()
        self._ensure_loaded()
        with self._lock:
            existing = self._records.get(record.record_id)
            if existing is not None:
                record.created_at = existing.created_at
            record.touch()
            self._records[record.record_id] = record
            self._flush()
        return record

    def put_many(self, records: Iterable[MemoryRecord]) -> list[MemoryRecord]:
        stored: list[MemoryRecord] = []
        for record in records:
            stored.append(self.put(record))
        return stored

    def edit(self, record_id: str, **changes: Any) -> MemoryRecord | None:
        """Change a record's value, note, permission, retention or enabled flag.

        Deliberately cannot change `key`, `type` or `scope`: those three make up
        the identity, and editing them would silently create a second record
        while appearing to modify one.
        """
        self._ensure_loaded()
        with self._lock:
            record = self._records.get(record_id)
            if record is None:
                return None

            if "value" in changes:
                record.value = changes["value"]
            if "note" in changes:
                record.note = str(changes["note"])[:400]
            if "enabled" in changes:
                record.enabled = bool(changes["enabled"])
            if "permission" in changes and changes["permission"]:
                record.permission = Permission(str(changes["permission"]))
            if "retention" in changes and changes["retention"]:
                record.retention = Retention(str(changes["retention"]))

            record.validate()
            record.touch()
            self._flush()
            return record

    def disable(self, record_id: str) -> MemoryRecord | None:
        return self.edit(record_id, enabled=False)

    def enable(self, record_id: str) -> MemoryRecord | None:
        return self.edit(record_id, enabled=True)

    def delete(self, record_id: str) -> bool:
        self._ensure_loaded()
        with self._lock:
            if self._records.pop(record_id, None) is None:
                return False
            self._flush()
            return True

    def delete_where(
        self,
        *,
        type: MemoryType | None = None,
        scope: MemoryScope | None = None,
        scope_ref: str = "",
    ) -> int:
        """Bulk delete by type or scope. Returns how many went."""
        self._ensure_loaded()
        with self._lock:
            doomed = [
                record_id
                for record_id, record in self._records.items()
                if (type is None or record.type is type)
                and (scope is None or record.scope is scope)
                and (not scope_ref or record.scope_ref == scope_ref)
            ]
            for record_id in doomed:
                del self._records[record_id]
            if doomed:
                self._flush()
            return len(doomed)

    def clear(self) -> int:
        """Delete everything. The operator's "forget all of it"."""
        self._ensure_loaded()
        with self._lock:
            count = len(self._records)
            self._records = {}
            self._flush()
            return count

    # -- reading --------------------------------------------------------
    def get(self, record_id: str) -> MemoryRecord | None:
        self._ensure_loaded()
        record = self._records.get(record_id)
        if record is None or record.expired:
            return None
        return record

    def records(
        self,
        *,
        type: MemoryType | None = None,
        scope: MemoryScope | None = None,
        scope_ref: str = "",
        include_disabled: bool = True,
        include_expired: bool = False,
    ) -> list[MemoryRecord]:
        self._ensure_loaded()
        with self._lock:
            out = list(self._records.values())
        return [
            record
            for record in out
            if (include_expired or not record.expired)
            and (include_disabled or record.enabled)
            and (type is None or record.type is type)
            and (scope is None or record.scope is scope)
            and (not scope_ref or record.scope_ref == scope_ref)
        ]

    def usable(self, **filters: Any) -> list[MemoryRecord]:
        """Records that may actually be read into a planning prompt."""
        return [r for r in self.records(**filters) if r.usable_in_context]

    def sweep(self) -> int:
        """Delete expired records from disk. Returns how many."""
        self._ensure_loaded()
        with self._lock:
            doomed = [rid for rid, record in self._records.items() if record.expired]
            for record_id in doomed:
                del self._records[record_id]
            if doomed:
                self._flush()
        return len(doomed)

    # -- operator control ------------------------------------------------
    def export(self) -> dict[str, Any]:
        """Everything stored, in a form the operator can read and keep.

        Includes disabled and expired records: an export that quietly omits
        rows is not an export, it is a summary.
        """
        self._ensure_loaded()
        records = self.records(include_disabled=True, include_expired=True)
        return {
            "exported_at": max((r.updated_at for r in records), default=""),
            "count": len(records),
            "records": [r.to_dict() for r in sorted(records, key=lambda r: r.created_at)],
            "path": str(self.path),
        }

    def summary(self) -> dict[str, Any]:
        records = self.records(include_expired=True)
        by_type: dict[str, int] = {}
        by_permission: dict[str, int] = {}
        for record in records:
            by_type[record.type.value] = by_type.get(record.type.value, 0) + 1
            by_permission[record.permission.value] = (
                by_permission.get(record.permission.value, 0) + 1
            )
        return {
            "total": len(records),
            "enabled": sum(1 for r in records if r.enabled),
            "expired": sum(1 for r in records if r.expired),
            "usable_in_context": sum(1 for r in records if r.usable_in_context),
            "by_type": by_type,
            "by_permission": by_permission,
            "path": str(self.path),
        }


store = KnowledgeStore()
