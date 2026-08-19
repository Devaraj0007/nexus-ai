"""Risk classification for every action Nexus may perform.

The classifier is deliberately independent of the AI layer: a model can suggest
an action but it cannot influence how dangerous that action is considered.
"""

from __future__ import annotations

import re
from enum import IntEnum
from pathlib import Path
from typing import Any


class RiskLevel(IntEnum):
    """Four-tier risk ladder (spec section 21)."""

    SAFE = 0  # read-only / trivially reversible
    MODERATE = 1  # creates or modifies non-sensitive state
    SENSITIVE = 2  # deletes, sends, installs, configures
    HIGH_RISK = 3  # administrative / system-level

    @property
    def label(self) -> str:
        return {
            RiskLevel.SAFE: "LEVEL 0 — SAFE",
            RiskLevel.MODERATE: "LEVEL 1 — MODERATE",
            RiskLevel.SENSITIVE: "LEVEL 2 — SENSITIVE",
            RiskLevel.HIGH_RISK: "LEVEL 3 — HIGH RISK",
        }[self]


# Paths that must never be written to or deleted, regardless of mode.
PROTECTED_PATH_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^[a-z]:\\windows($|\\)",
        r"^[a-z]:\\program files($|\\)",
        r"^[a-z]:\\program files \(x86\)($|\\)",
        r"^[a-z]:\\programdata($|\\)",
        r"^[a-z]:\\\$recycle\.bin($|\\)",
        r"^[a-z]:\\system volume information($|\\)",
        r"^[a-z]:\\boot($|\\)",
        r"^[a-z]:\\perflogs($|\\)",
        r"\\appdata\\roaming\\microsoft\\windows\\start menu\\programs\\startup($|\\)",
        r"\\\.ssh($|\\)",
        r"\\\.aws($|\\)",
        r"\\\.gnupg($|\\)",
        r"\\ntuser\.dat",
    )
)

# Filenames that indicate credentials even inside an approved workspace.
SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "credentials",
        "secrets.json",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
    }
)

# Substrings that make a shell-ish string categorically unacceptable.
FORBIDDEN_COMMAND_TOKENS: tuple[str, ...] = (
    "format ",
    "diskpart",
    "vssadmin",
    "bcdedit",
    "cipher /w",
    "reg delete",
    "net user",
    "netsh advfirewall",
    "sc delete",
    "takeown",
    "icacls",
    "schtasks /create",
    "rundll32",
    "mshta",
    "certutil -urlcache",
    "invoke-expression",
    "iex(",
    "downloadstring",
    "frombase64string",
    "set-mppreference",
    "add-mppreference",
    "disable-windowsoptionalfeature",
    "start-process -verb runas",
    "runas /user:administrator",
    "rm -rf /",
    "del /f /s /q c:\\",
    "shutdown",
)


def is_protected_path(path: str | Path) -> bool:
    """True when the path touches an OS-critical or credential location."""
    try:
        resolved = str(Path(path).expanduser().resolve())
    except (OSError, ValueError, RuntimeError):
        return True  # unresolvable -> treat as protected

    if any(pattern.search(resolved) for pattern in PROTECTED_PATH_PATTERNS):
        return True
    return Path(resolved).name.lower() in SENSITIVE_FILENAMES


def contains_forbidden_command(text: str) -> str | None:
    """Return the offending token when `text` looks like a dangerous command."""
    lowered = text.lower()
    for token in FORBIDDEN_COMMAND_TOKENS:
        if token in lowered:
            return token.strip()
    return None


def classify(tool_name: str, parameters: dict[str, Any], base_level: RiskLevel) -> RiskLevel:
    """Escalate a tool's declared risk based on its actual parameters.

    A tool declares a *floor*. Parameters can only push the level up, never down.
    """
    level = base_level

    for key, value in parameters.items():
        if not isinstance(value, str):
            continue

        if key in {"path", "source", "destination", "directory", "target"}:
            if is_protected_path(value):
                level = max(level, RiskLevel.HIGH_RISK)

        offender = contains_forbidden_command(value)
        if offender is not None:
            level = max(level, RiskLevel.HIGH_RISK)

    # Recursive deletes are always at least sensitive.
    if tool_name in {"delete_file", "delete_folder"} and parameters.get("recursive"):
        level = max(level, RiskLevel.SENSITIVE)

    # Forcibly terminating a process can destroy unsaved work.
    if tool_name == "close_application" and parameters.get("force"):
        level = max(level, RiskLevel.SENSITIVE)

    # Typing into an unknown window is riskier than clicking.
    if tool_name == "type_text" and len(str(parameters.get("text", ""))) > 500:
        level = max(level, RiskLevel.MODERATE)

    return level
