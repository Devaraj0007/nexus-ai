"""Version and build information (phase 10.18).

One source of truth. The version lived in three places before this — the
FastAPI app, the root endpoint, and `package.json` — which is two places to
forget when releasing.

Semantic versioning, with the caveat stated honestly: the version tracks the
phase plan, not a frozen API. 1.9.0 is phase 19.
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

VERSION = "1.9.0"
NAME = "Nexus"
DESCRIPTION = "AI desktop operating environment — reason, act, observe, verify, recover."

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class BuildInfo:
    name: str
    version: str
    python: str
    platform: str
    commit: str
    built_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "python": self.python,
            "platform": self.platform,
            "commit": self.commit,
            "built_at": self.built_at,
        }


def _commit() -> str:
    """The git commit, if this is a checkout. Absent in a packaged build, which
    is not an error — a released installer has no repository."""
    head = PROJECT_ROOT / ".git" / "HEAD"
    try:
        content = head.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if content.startswith("ref:"):
        ref = PROJECT_ROOT / ".git" / content.split(" ", 1)[1].strip()
        try:
            return ref.read_text(encoding="utf-8").strip()[:12]
        except OSError:
            return ""
    return content[:12]


@lru_cache(maxsize=1)
def build_info() -> BuildInfo:
    return BuildInfo(
        name=NAME,
        version=VERSION,
        python=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform=f"{platform.system()} {platform.release()}",
        commit=_commit(),
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def user_agent() -> str:
    return f"{NAME}/{VERSION} (Python {build_info().python}; {build_info().platform})"
