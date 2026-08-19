"""Memory types and their rules (phase 18, steps 18.5 and 18.7).

Nexus already had memory: conversation turns, task history, preferences and a
semantic store. What it did not have was a *typed* memory with rules attached
to each type — and without that, "delete what Nexus knows about me" has no
answer, because nobody can say what is stored, where it came from, or when it
should have expired.

Five types, and they are not interchangeable:

    TASK          what one execution did. Short-lived, factual.
    WORKFLOW      how a repeated job is done here.
    APPLICATION   how one application behaves on this machine.
    PROJECT       what a piece of work involves: paths, tools, conventions.
    USER_APPROVED what the operator explicitly told Nexus about themselves.

Every record carries the five fields the spec demands — source, timestamp,
scope, retention and permission — and they are enforced rather than recorded:

**Source** says where a fact came from, and it is what decides trust. A fact the
user typed is `USER`; one derived from an execution is `OBSERVATION`; one that
came out of a document is `EXTERNAL` and can never be promoted, whatever it
claims about itself.

**Retention** is a real expiry. `expired` is computed from the record's own
timestamp, and the store drops expired records on read as well as on sweep — so
a retention policy holds even if the sweep never runs.

**Permission** is the scope of use: whether a record may be read into planning
context, and whether it may leave the device. `SENSITIVE` records never do.

Nothing here stores a credential. `REFUSED_KEYS` is checked on every write,
because the way a secret ends up in a memory store is that someone adds a
helpful field for it.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from memory.trust import TrustLevel


class MemoryType(str, Enum):
    TASK = "task"
    WORKFLOW = "workflow"
    APPLICATION = "application"
    PROJECT = "project"
    USER_APPROVED = "user_approved"


class MemorySource(str, Enum):
    #: The operator said so, explicitly.
    USER = "user"
    #: Derived from something Nexus itself observed or executed.
    OBSERVATION = "observation"
    #: A document, a web page, a file. Untrusted, permanently.
    EXTERNAL = "external"


class MemoryScope(str, Enum):
    """How widely a record may be used."""

    #: Usable anywhere Nexus plans.
    GLOBAL = "global"
    #: Only when the named application is involved.
    APPLICATION = "application"
    #: Only within the named project.
    PROJECT = "project"
    #: Only for the execution that created it.
    EXECUTION = "execution"


class Retention(str, Enum):
    SESSION = "session"        # dropped when the process restarts
    SHORT = "short"            # 7 days
    LONG = "long"              # 180 days
    PERMANENT = "permanent"    # until the user deletes it


class Permission(str, Enum):
    """What may be done with a record."""

    #: May be read into planning context, and may leave the device if a
    #: provider needs it.
    SHAREABLE = "shareable"
    #: May be read into planning context on this machine only.
    LOCAL_ONLY = "local_only"
    #: Stored, listed and deletable, but never read into a prompt.
    SENSITIVE = "sensitive"


_RETENTION_DAYS: dict[Retention, int | None] = {
    Retention.SESSION: 0,
    Retention.SHORT: 7,
    Retention.LONG: 180,
    Retention.PERMANENT: None,
}

#: Trust ceiling per source. External content cannot be promoted by asking.
_TRUST_BY_SOURCE: dict[MemorySource, TrustLevel] = {
    MemorySource.USER: TrustLevel.USER_APPROVED,
    MemorySource.OBSERVATION: TrustLevel.UNTRUSTED,
    MemorySource.EXTERNAL: TrustLevel.EXTERNAL,
}

#: Key names that must never appear in a stored record's data.
REFUSED_KEYS = frozenset(
    {
        "password", "passwd", "secret", "token", "api_key", "apikey",
        "credential", "credentials", "authorization", "bearer", "private_key",
        "ssh_key", "session_cookie", "cookie", "pin", "otp", "mfa",
    }
)

#: Values that look like a secret whatever they are called. Conservative on
#: purpose: a false positive costs one refused write with a clear reason, a
#: false negative writes a live key to disk.
_SECRET_VALUE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|nvapi-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|eyJ[A-Za-z0-9_-]{20,}\.)"
)

#: Attributes Nexus does not infer and will not store as derived facts. The
#: spec says not to infer sensitive personal attributes; this is the list, and
#: it applies to *derived* records — the operator may still write whatever they
#: choose about themselves under USER_APPROVED.
SENSITIVE_ATTRIBUTES = frozenset(
    {
        "health", "medical", "diagnosis", "religion", "religious", "ethnicity",
        "race", "sexuality", "sexual_orientation", "political", "politics",
        "immigration", "biometric", "salary", "income", "criminal",
    }
)


class MemoryRejected(Exception):
    """A record violated a storage rule and was refused."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def _scan(value: Any, path: str = "") -> list[str]:
    """Find refused keys and secret-shaped values anywhere in a payload."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, inner in value.items():
            here = f"{path}.{key}" if path else str(key)
            if str(key).lower() in REFUSED_KEYS:
                found.append(here)
            found.extend(_scan(inner, here))
    elif isinstance(value, (list, tuple)):
        for index, inner in enumerate(value):
            found.extend(_scan(inner, f"{path}[{index}]"))
    elif isinstance(value, str) and _SECRET_VALUE.search(value):
        found.append(f"{path or 'value'} (looks like a credential)")
    return found


@dataclass
class MemoryRecord:
    """One remembered fact, with the rules that govern it."""

    key: str
    value: Any
    type: MemoryType = MemoryType.TASK
    source: MemorySource = MemorySource.OBSERVATION
    scope: MemoryScope = MemoryScope.GLOBAL
    #: What the scope refers to: an application name, a project id, an
    #: execution id. Empty for GLOBAL.
    scope_ref: str = ""
    retention: Retention = Retention.SHORT
    permission: Permission = Permission.LOCAL_ONLY
    created_at: str = field(default_factory=lambda: _iso(_now()))
    updated_at: str = field(default_factory=lambda: _iso(_now()))
    #: Set when the operator disables a record without deleting it.
    enabled: bool = True
    note: str = ""

    @property
    def record_id(self) -> str:
        """Stable id: the same fact in the same scope is the same record."""
        digest = hashlib.sha256(
            f"{self.type.value}|{self.scope.value}|{self.scope_ref}|{self.key}".encode()
        ).hexdigest()
        return digest[:16]

    @property
    def trust(self) -> TrustLevel:
        return _TRUST_BY_SOURCE[self.source]

    @property
    def expires_at(self) -> str:
        days = _RETENTION_DAYS[self.retention]
        if days is None:
            return ""
        created = self._created()
        return _iso(created + timedelta(days=days))

    def _created(self) -> datetime:
        try:
            moment = datetime.fromisoformat(self.created_at)
        except ValueError:
            return _now()
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)

    @property
    def expired(self) -> bool:
        """Computed from the record itself, so retention holds without a sweep."""
        days = _RETENTION_DAYS[self.retention]
        if days is None:
            return False
        if days == 0:
            # SESSION records are dropped by the store on load; within a
            # running process they remain valid.
            return False
        return _now() > self._created() + timedelta(days=days)

    @property
    def usable_in_context(self) -> bool:
        """Whether this may be read into a planning prompt at all."""
        return (
            self.enabled
            and not self.expired
            and self.permission is not Permission.SENSITIVE
        )

    @property
    def may_leave_device(self) -> bool:
        return self.permission is Permission.SHAREABLE

    def validate(self) -> None:
        """Raise `MemoryRejected` if this record must not be stored."""
        if not self.key or not str(self.key).strip():
            raise MemoryRejected("a memory record needs a key")

        # The record's own key is a name too: `key="api_key"` is exactly how a
        # credential arrives, and scanning only the payload would miss it.
        offenders: list[str] = []
        leaf = str(self.key).split(":")[-1].strip().lower()
        if leaf in REFUSED_KEYS or str(self.key).strip().lower() in REFUSED_KEYS:
            offenders.append(f"key '{self.key}'")
        offenders.extend(_scan(self.value if isinstance(self.value, (dict, list)) else
                               {"value": self.value}))
        if offenders:
            raise MemoryRejected(
                "refusing to store what looks like a credential: "
                + ", ".join(sorted(set(offenders))[:5])
            )

        # Sensitive attributes are refused as *derived* facts. The operator may
        # still record anything about themselves explicitly.
        if self.source is not MemorySource.USER:
            haystack = f"{self.key} {self.value}".lower()
            hits = [a for a in SENSITIVE_ATTRIBUTES if a in haystack]
            if hits:
                raise MemoryRejected(
                    "Nexus does not infer sensitive personal attributes "
                    f"({', '.join(sorted(hits)[:3])}); this can only be stored if "
                    "the operator records it explicitly"
                )

        if self.scope is not MemoryScope.GLOBAL and not self.scope_ref:
            raise MemoryRejected(
                f"a {self.scope.value}-scoped record must name what it is scoped to"
            )

    def touch(self) -> None:
        self.updated_at = _iso(_now())

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "key": self.key,
            "value": self.value,
            "type": self.type.value,
            "source": self.source.value,
            "trust": self.trust.value,
            "scope": self.scope.value,
            "scope_ref": self.scope_ref,
            "retention": self.retention.value,
            "expires_at": self.expires_at,
            "expired": self.expired,
            "permission": self.permission.value,
            "enabled": self.enabled,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "note": self.note,
            "usable_in_context": self.usable_in_context,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MemoryRecord":
        def _enum(enum_cls, value, default):
            try:
                return enum_cls(str(value))
            except ValueError:
                return default

        return cls(
            key=str(payload.get("key", "")),
            value=payload.get("value"),
            type=_enum(MemoryType, payload.get("type"), MemoryType.TASK),
            source=_enum(MemorySource, payload.get("source"), MemorySource.OBSERVATION),
            scope=_enum(MemoryScope, payload.get("scope"), MemoryScope.GLOBAL),
            scope_ref=str(payload.get("scope_ref", "")),
            retention=_enum(Retention, payload.get("retention"), Retention.SHORT),
            permission=_enum(Permission, payload.get("permission"), Permission.LOCAL_ONLY),
            created_at=str(payload.get("created_at", _iso(_now()))),
            updated_at=str(payload.get("updated_at", _iso(_now()))),
            enabled=bool(payload.get("enabled", True)),
            note=str(payload.get("note", "")),
        )
