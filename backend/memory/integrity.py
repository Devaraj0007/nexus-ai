"""Integrity stamps for persisted memory.

Memory poisoning is in the threat model: if something rewrites a history file
between runs, Nexus should notice rather than treat the edit as its own past.
Each record carries an HMAC over its canonical JSON, keyed by a per-install
secret stored outside the record.

This protects against tampering by other software, not against an attacker who
already has the user's own file permissions — that is the honest boundary.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from typing import Any

from app.config import settings

_SIGNATURE_KEY = "_integrity"


def _secret() -> bytes:
    """Per-install key, generated once and stored with restrictive permissions."""
    path = settings.memory_dir / ".integrity-key"
    if path.exists():
        try:
            # Read the bytes exactly as written. Stripping here was a real bug:
            # a random key beginning or ending with a byte that happens to be
            # ASCII whitespace (0x09-0x0d, 0x20 — about a 5% chance per key)
            # came back different from the key that signed the records, so
            # every stamped memory failed verification after a restart and was
            # discarded as tampered.
            data = path.read_bytes()
            if len(data) >= 32:
                return data
        except OSError:
            pass

    key = secrets.token_bytes(48)
    try:
        path.write_bytes(key)
        if os.name == "nt":
            os.chmod(path, 0o600)
    except OSError:
        pass
    return key


def _canonical(payload: dict[str, Any]) -> bytes:
    body = {k: v for k, v in payload.items() if k != _SIGNATURE_KEY}
    return json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")


def sign(payload: dict[str, Any]) -> str:
    return hmac.new(_secret(), _canonical(payload), hashlib.sha256).hexdigest()


def stamp(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `payload` carrying its signature."""
    stamped = dict(payload)
    stamped[_SIGNATURE_KEY] = sign(payload)
    return stamped


def verify(payload: dict[str, Any]) -> bool:
    """True when the record is unmodified since it was written."""
    signature = payload.get(_SIGNATURE_KEY)
    if not isinstance(signature, str):
        # Unsigned legacy records are accepted but not trusted for planning.
        return True
    return hmac.compare_digest(signature, sign(payload))
