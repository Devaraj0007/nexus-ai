"""Local-first policy and inference routing (phase 11, steps 16 and 17).

Two jobs.

**Local-first.** Some things never leave this machine, and that is a policy
rather than a preference: screen pixels, keystrokes, the filesystem, the
browser session, credentials. `may_leave_device` is the single place that
decides, so a future cloud feature has to argue with one function rather than
quietly adding a network call somewhere.

**Routing.** Inference can happen locally or at NVIDIA. Phase 11 does not build
intelligent routing — the spec says not to — it builds the interface and a
deliberately simple rule: use what is available, prefer local when the payload
is sensitive, and report which was chosen and why.

**Usage tracking.** Every NVIDIA call's latency and outcome is recorded here so
the cost of the remote path is visible. NVIDIA remains an AI service that
returns structured decisions; it never touches the operating system, and
nothing in this module gives it a route to one.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("nexus.intelligence.routing")


class DataClass(str, Enum):
    """What kind of data a request carries. Drives the local-first decision."""

    SCREEN = "screen"            # pixels, OCR text
    INPUT = "input"              # keystrokes, mouse
    FILESYSTEM = "filesystem"    # paths, file contents
    CREDENTIALS = "credentials"
    BROWSER_SESSION = "browser_session"
    APPLICATION_STATE = "application_state"
    USER_REQUEST = "user_request"    # what the user typed or said
    PUBLIC_CONTENT = "public_content"  # already-public web text


#: Never leaves the device, whatever a provider offers. Screen pixels are on
#: this list even though vision models want them: a screenshot of this desktop
#: may contain anything that was on it.
DEVICE_ONLY = frozenset(
    {DataClass.CREDENTIALS, DataClass.INPUT, DataClass.BROWSER_SESSION, DataClass.SCREEN}
)


def may_leave_device(data_class: DataClass) -> tuple[bool, str]:
    """Whether this class of data may be sent to a remote service."""
    if data_class in DEVICE_ONLY:
        return False, f"{data_class.value} is device-only under the local-first policy"
    return True, ""


class Destination(str, Enum):
    LOCAL = "local"
    NVIDIA = "nvidia"
    NONE = "none"


@dataclass
class RoutingDecision:
    destination: Destination
    reason: str
    data_class: DataClass = DataClass.USER_REQUEST
    rejected: list[tuple[str, str]] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.destination is not Destination.NONE

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination.value,
            "reason": self.reason,
            "data_class": self.data_class.value,
            "rejected": [{"destination": d, "reason": r} for d, r in self.rejected],
        }


class InferenceRouter:
    """Chooses where inference happens. Deliberately simple in phase 11."""

    def __init__(self) -> None:
        self._local_available = False

    def set_local_available(self, available: bool) -> None:
        """Registered by a local provider when one is installed.

        None ships in phase 11, so this is False and the router says so
        honestly rather than pretending a local path exists.
        """
        self._local_available = bool(available)

    @property
    def local_available(self) -> bool:
        return self._local_available

    def route(self, data_class: DataClass = DataClass.USER_REQUEST) -> RoutingDecision:
        from app.config import settings

        rejected: list[tuple[str, str]] = []

        allowed, reason = may_leave_device(data_class)

        if self._local_available:
            return RoutingDecision(
                Destination.LOCAL, "a local model is available", data_class, rejected
            )
        rejected.append((Destination.LOCAL.value, "no local model is installed"))

        if not allowed:
            # The honest outcome: this work cannot be done at all right now,
            # rather than being quietly sent somewhere it must not go.
            rejected.append((Destination.NVIDIA.value, reason))
            return RoutingDecision(
                Destination.NONE,
                f"{reason}, and no local model is installed to handle it here",
                data_class,
                rejected,
            )

        if settings.ai_configured:
            return RoutingDecision(
                Destination.NVIDIA, "NVIDIA is configured", data_class, rejected
            )
        rejected.append((Destination.NVIDIA.value, "no API key is configured"))

        return RoutingDecision(
            Destination.NONE,
            "no inference provider is available; deterministic paths still work",
            data_class,
            rejected,
        )


router = InferenceRouter()


@dataclass
class ProviderUsage:
    """Rolling counters for one AI provider (step 17)."""

    provider: str
    calls: int = 0
    failures: int = 0
    total_latency_ms: int = 0
    last_latency_ms: int = 0
    last_error: str = ""
    last_model: str = ""

    @property
    def average_latency_ms(self) -> int:
        return int(self.total_latency_ms / self.calls) if self.calls else 0

    @property
    def failure_rate(self) -> float:
        return round(self.failures / self.calls, 3) if self.calls else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "calls": self.calls,
            "failures": self.failures,
            "failure_rate": self.failure_rate,
            "average_latency_ms": self.average_latency_ms,
            "last_latency_ms": self.last_latency_ms,
            "last_model": self.last_model,
            # Never the request or the response — only that one failed and why.
            "last_error": self.last_error[:200],
        }


class UsageTracker:
    """What the remote path is costing. No payloads, ever."""

    def __init__(self) -> None:
        self._usage: dict[str, ProviderUsage] = {}
        self._lock = threading.Lock()

    def record(
        self,
        provider: str,
        *,
        latency_ms: int,
        model: str = "",
        error: str = "",
    ) -> None:
        with self._lock:
            usage = self._usage.setdefault(provider, ProviderUsage(provider=provider))
            usage.calls += 1
            usage.total_latency_ms += max(0, latency_ms)
            usage.last_latency_ms = max(0, latency_ms)
            usage.last_model = model or usage.last_model
            if error:
                usage.failures += 1
                usage.last_error = error

    def get(self, provider: str) -> ProviderUsage | None:
        with self._lock:
            return self._usage.get(provider)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {name: usage.to_dict() for name, usage in sorted(self._usage.items())}

    def reset(self) -> None:
        with self._lock:
            self._usage.clear()


usage = UsageTracker()


class track:
    """Context manager timing one provider call.

    Records latency whether the call succeeds or raises, because a provider
    that fails slowly is exactly the case worth seeing.
    """

    def __init__(self, provider: str, model: str = "") -> None:
        self.provider = provider
        self.model = model
        self._started = 0.0

    def __enter__(self) -> "track":
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        elapsed = int((time.perf_counter() - self._started) * 1000)
        usage.record(
            self.provider,
            latency_ms=elapsed,
            model=self.model,
            error=f"{exc_type.__name__}: {exc}"[:200] if exc_type else "",
        )
        return False  # never swallow
