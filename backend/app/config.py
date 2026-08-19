"""Centralised Nexus configuration.

Every tunable lives here. Secrets are read from the environment only and are
never echoed back to the frontend (see `Settings.public_dict`).
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"


class AutomationMode(str, Enum):
    """Controls how much of the real machine the automation engine may touch."""

    TEST = "test"
    PRODUCTION = "production"


class SecurityLevel(str, Enum):
    """How aggressively the policy engine demands confirmation."""

    PARANOID = "paranoid"  # confirm anything above LEVEL 0
    BALANCED = "balanced"  # confirm LEVEL 2 and above
    PERMISSIVE = "permissive"  # confirm LEVEL 3 only


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- AI provider -------------------------------------------------
    nvidia_api_key: str = Field(default="", alias="NVIDIA_API_KEY")
    #: Chosen for latency: ~1.4s on the real planner prompt, versus ~6.5s for
    #: nemotron-super-49b and ~15s for reasoning models, which spend their token
    #: budget thinking before answering.
    #:
    #: But latency is not the only axis, and this default is not a
    #: recommendation. Measured 2026-08-16 on a three-stage browser request,
    #: 8b planned in 2.3s and produced a *structurally invalid* plan — it
    #: called `open_application` for the browser and then browser steps with no
    #: `browser_open`, which `agent.plan_validator` rejects. The 49B took 13.7s
    #: and got it right. Benchmark your own commands before changing this:
    #: `scripts/benchmark.py` measures the speed, and `agent.plan_validator`
    #: is what tells you whether the faster answer was usable.
    nvidia_model: str = Field(default="meta/llama-3.1-8b-instruct", alias="NVIDIA_MODEL")
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1", alias="NVIDIA_BASE_URL"
    )
    nvidia_vision_model: str = Field(
        default="meta/llama-3.2-90b-vision-instruct", alias="NVIDIA_VISION_MODEL"
    )
    nvidia_embed_model: str = Field(
        default="nvidia/nv-embedqa-e5-v5", alias="NVIDIA_EMBED_MODEL"
    )
    nvidia_timeout: float = Field(default=60.0, alias="NVIDIA_TIMEOUT")
    nvidia_max_retries: int = Field(default=2, alias="NVIDIA_MAX_RETRIES")

    # ---- Server ------------------------------------------------------
    backend_host: str = Field(default="127.0.0.1", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    frontend_url: str = Field(default="http://localhost:3000", alias="FRONTEND_URL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ---- Automation --------------------------------------------------
    automation_mode: AutomationMode = Field(
        default=AutomationMode.TEST, alias="NEXUS_AUTOMATION_MODE"
    )
    security_level: SecurityLevel = Field(
        default=SecurityLevel.BALANCED, alias="NEXUS_SECURITY_LEVEL"
    )
    approved_workspace: str = Field(default="", alias="NEXUS_APPROVED_WORKSPACE")

    #: How long a desktop snapshot may be reused before it is re-read. Short:
    #: the user is also using this machine, so the world moves without us.
    world_state_ttl: float = Field(default=5.0, alias="NEXUS_WORLD_STATE_TTL")

    max_steps: int = Field(default=25, alias="NEXUS_MAX_STEPS")
    max_recovery_attempts: int = Field(default=3, alias="NEXUS_MAX_RECOVERY")
    max_graph_iterations: int = Field(default=60, alias="NEXUS_MAX_ITERATIONS")
    step_timeout_seconds: float = Field(default=45.0, alias="NEXUS_STEP_TIMEOUT")
    permission_timeout_seconds: float = Field(default=120.0, alias="NEXUS_PERMISSION_TIMEOUT")

    # ---- Voice -------------------------------------------------------
    stt_provider: str = Field(default="auto", alias="NEXUS_STT_PROVIDER")
    tts_provider: str = Field(default="sapi", alias="NEXUS_TTS_PROVIDER")
    tts_voice: str = Field(default="", alias="NEXUS_TTS_VOICE")
    tts_rate: int = Field(default=185, alias="NEXUS_TTS_RATE")
    wake_word: str = Field(default="nexus", alias="NEXUS_WAKE_WORD")
    voice_enabled: bool = Field(default=True, alias="NEXUS_VOICE_ENABLED")

    # ---- Observation -------------------------------------------------
    screenshot_scale: float = Field(default=0.5, alias="NEXUS_SCREENSHOT_SCALE")
    screenshot_retention: int = Field(default=60, alias="NEXUS_SCREENSHOT_RETENTION")
    ocr_enabled: bool = Field(default=True, alias="NEXUS_OCR_ENABLED")

    # ---- Memory / retrieval ------------------------------------------
    rag_enabled: bool = Field(default=True, alias="NEXUS_RAG_ENABLED")
    #: Use the NVIDIA embedding endpoint when a key is present. Off falls back
    #: to the local lexical embedder, which needs no network.
    rag_embeddings_remote: bool = Field(default=True, alias="NEXUS_RAG_REMOTE_EMBEDDINGS")
    rag_top_k: int = Field(default=4, alias="NEXUS_RAG_TOP_K")
    #: 0 means "use the active embedding provider's own floor" — cosine scores
    #: are not comparable between providers, so one global number is wrong for
    #: at least one of them.
    rag_min_score: float = Field(default=0.0, alias="NEXUS_RAG_MIN_SCORE")

    # ---- Routing (phase 19) ------------------------------------------
    #: The default routing objective: low_latency | low_cost | privacy_first |
    #: quality_first | balanced. Not a universal strategy — the spec's point is
    #: that there is no single right answer, so this is a configured default
    #: that any individual request may override.
    routing_objective: str = Field(default="balanced", alias="NEXUS_ROUTING_OBJECTIVE")
    #: Marginal cost of one remote provider call, in whatever unit the operator
    #: accounts in. 0.0 means "not priced": the router then treats the remote
    #: cost as *unknown* rather than as free, which is the honest reading.
    provider_cost_per_call: float = Field(
        default=0.0, alias="NEXUS_PROVIDER_COST_PER_CALL"
    )
    #: Below this the router uses its deterministic fallback instead of its
    #: preferred candidate.
    routing_min_confidence: float = Field(
        default=0.35, alias="NEXUS_ROUTING_MIN_CONFIDENCE"
    )

    # ---- Distributed (phase 14) --------------------------------------
    #: Off by default. Turning on multi-computer execution is a decision, not a
    #: default: it is the difference between a program that can only touch this
    #: machine and one that can be asked to touch others.
    distributed_enabled: bool = Field(default=False, alias="NEXUS_DISTRIBUTED_ENABLED")
    #: How often trusted devices are asked whether they are still there.
    device_heartbeat_interval: float = Field(default=30.0, alias="NEXUS_DEVICE_HEARTBEAT_INTERVAL")
    #: How long a device may go unheard before its heartbeat is late (step 7).
    device_heartbeat_timeout: float = Field(default=90.0, alias="NEXUS_DEVICE_HEARTBEAT_TIMEOUT")
    #: Consecutive late heartbeats before a device is called OFFLINE. Above one
    #: on purpose: a single dropped packet is not an outage.
    device_missed_heartbeats: int = Field(default=3, alias="NEXUS_DEVICE_MISSED_HEARTBEATS")

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @field_validator("device_missed_heartbeats")
    @classmethod
    def _at_least_two(cls, v: int) -> int:
        # One is not a valid answer here — it would make every transient
        # network hiccup an outage, which is the failure mode step 7 names.
        return max(2, int(v))

    # ---- Derived paths ------------------------------------------------
    @property
    def data_dir(self) -> Path:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        return DATA_DIR

    @property
    def screenshot_dir(self) -> Path:
        p = self.data_dir / "screenshots"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def audit_dir(self) -> Path:
        p = self.data_dir / "audit"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def memory_dir(self) -> Path:
        p = self.data_dir / "memory"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def is_test_mode(self) -> bool:
        return self.automation_mode is AutomationMode.TEST

    @property
    def ai_configured(self) -> bool:
        return bool(self.nvidia_api_key.strip())

    @property
    def workspace_roots(self) -> list[Path]:
        """Filesystem locations Nexus is allowed to write to.

        In test mode this collapses to the project sandbox only.
        """
        sandbox = self.data_dir / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        if self.is_test_mode:
            return [sandbox.resolve()]

        roots: list[Path] = [sandbox.resolve()]
        home = Path(os.path.expanduser("~"))
        for candidate in (home / "Desktop", home / "Documents", home / "Downloads"):
            if candidate.exists():
                roots.append(candidate.resolve())
        for extra in filter(None, (s.strip() for s in self.approved_workspace.split(";"))):
            p = Path(extra).expanduser()
            if p.exists():
                roots.append(p.resolve())
        return roots

    def public_dict(self) -> dict:
        """Safe-to-serialise view. Never contains secrets."""
        return {
            "automation_mode": self.automation_mode.value,
            "security_level": self.security_level.value,
            "nvidia_model": self.nvidia_model,
            "nvidia_configured": self.ai_configured,
            "max_steps": self.max_steps,
            "max_recovery_attempts": self.max_recovery_attempts,
            "voice_enabled": self.voice_enabled,
            "stt_provider": self.stt_provider,
            "tts_provider": self.tts_provider,
            "wake_word": self.wake_word,
            "workspace_roots": [str(p) for p in self.workspace_roots],
            "distributed_enabled": self.distributed_enabled,
            "routing_objective": self.routing_objective,
            "device_heartbeat_timeout": self.device_heartbeat_timeout,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
