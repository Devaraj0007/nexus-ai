"""Compute routing (phase 19, step 19.4).

Whether this machine can actually take a piece of work: CPU, RAM, GPU, VRAM,
current load, and whether the model a task needs is installed at all.

Two deliberate omissions, both from the spec.

**No workload migration.** There is no function here that moves a running task
to another machine. Phase 14 dispatches a *task* to a device that then decides
for itself whether to run it; migrating live work would mean shipping process
state across a trust boundary, which is not a routing decision, it is a
different product.

**No invented capacity.** When psutil is missing, load is `None` and the
decision says the load could not be read — it does not assume the machine is
idle. An unmeasured resource is never scored as abundant.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("nexus.routing.compute")

#: Above this CPU or memory usage the machine is busy enough that adding a
#: model inference makes both jobs slower.
BUSY_CPU_PERCENT = 85.0
BUSY_MEMORY_PERCENT = 90.0

#: RAM a CPU-hosted model needs beyond its weights.
RAM_HEADROOM_MB = 1024


@dataclass
class ComputeSnapshot:
    """What this machine has right now."""

    cpu_cores: int = 0
    cpu_percent: float | None = None
    memory_total_mb: int = 0
    memory_available_mb: int | None = None
    gpu_present: bool = False
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_free_mb: int | None = None
    measured: bool = False
    detail: str = ""

    @property
    def busy(self) -> bool | None:
        """None when load could not be measured — not False."""
        if self.cpu_percent is None and self.memory_available_mb is None:
            return None
        if self.cpu_percent is not None and self.cpu_percent >= BUSY_CPU_PERCENT:
            return True
        if self.memory_total_mb and self.memory_available_mb is not None:
            used = 1.0 - (self.memory_available_mb / self.memory_total_mb)
            if used * 100 >= BUSY_MEMORY_PERCENT:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_cores": self.cpu_cores,
            "cpu_percent": self.cpu_percent,
            "memory_total_mb": self.memory_total_mb,
            "memory_available_mb": self.memory_available_mb,
            "gpu_present": self.gpu_present,
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "busy": self.busy,
            "measured": self.measured,
            "detail": self.detail,
        }


@dataclass
class ComputeDecision:
    """Whether a workload fits here, and what is missing if not."""

    fits: bool = False
    on_gpu: bool = False
    reason: str = ""
    missing: list[str] = field(default_factory=list)
    snapshot: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fits": self.fits,
            "on_gpu": self.on_gpu,
            "reason": self.reason,
            "missing": self.missing,
            "snapshot": self.snapshot,
        }


def snapshot() -> ComputeSnapshot:
    """Read this machine's resources. Never raises; says what it could not read."""
    from perception.gpu import detect

    state = ComputeSnapshot()

    try:
        import psutil  # type: ignore

        state.cpu_cores = psutil.cpu_count(logical=True) or 0
        state.cpu_percent = float(psutil.cpu_percent(interval=0.0))
        memory = psutil.virtual_memory()
        state.memory_total_mb = int(memory.total / (1024 * 1024))
        state.memory_available_mb = int(memory.available / (1024 * 1024))
        state.measured = True
    except Exception as exc:  # noqa: BLE001
        log.debug("psutil unavailable: %s", exc)
        state.detail = "CPU and memory could not be read on this machine"

    hardware = detect()
    state.gpu_present = hardware.present
    if hardware.present and hardware.devices:
        state.gpu_name = hardware.devices[0].name
        state.vram_total_mb = hardware.total_vram_mb
        state.vram_free_mb = hardware.free_vram_mb
    elif hardware.reason:
        state.detail = (state.detail + "; " if state.detail else "") + hardware.reason

    return state


def can_run(
    *, vram_mb: int = 0, ram_mb: int = 0, require_gpu: bool = False
) -> ComputeDecision:
    """Whether a workload of this size fits on this machine right now."""
    state = snapshot()
    decision = ComputeDecision(snapshot=state.to_dict())

    if require_gpu or vram_mb:
        from perception.gpu import can_host

        vram = can_host(vram_mb) if vram_mb else None
        if not state.gpu_present:
            decision.missing.append("gpu")
            decision.reason = (
                state.detail or "no GPU is present on this machine"
            )
            return decision
        if vram is not None and not vram.sufficient:
            decision.missing.append("vram")
            decision.reason = vram.reason
            return decision
        decision.on_gpu = True

    if ram_mb:
        needed = ram_mb + RAM_HEADROOM_MB
        if state.memory_available_mb is None:
            decision.missing.append("memory_measurement")
            decision.reason = (
                f"{needed} MB of RAM is needed and available memory could not be read"
            )
            return decision
        if state.memory_available_mb < needed:
            decision.missing.append("memory")
            decision.reason = (
                f"{state.memory_available_mb} MB available against {needed} MB required"
            )
            return decision

    if state.busy is True:
        decision.missing.append("headroom")
        decision.reason = (
            f"this machine is busy (cpu {state.cpu_percent}%); another destination "
            "will finish sooner"
        )
        return decision

    decision.fits = True
    decision.reason = (
        f"fits on {'the GPU' if decision.on_gpu else 'the CPU'}"
        + (f" — {state.detail}" if state.detail else "")
    )
    return decision


def local_model_available(capability: str) -> tuple[bool, str]:
    """Whether a local model exists for a capability, and why not.

    Honest by default: Nexus bundles no local language model, so `reasoning`
    is unavailable locally unless a provider has registered itself with
    `intelligence.routing.router.set_local_available(True)`. The perception
    capabilities are different — OCR and the local vision pass are genuinely
    local, when their engines are installed.
    """
    capability = (capability or "").strip().lower()

    if capability in {"reasoning", "embedding"}:
        from intelligence.routing import router

        if router.local_available:
            return True, "a local model has registered itself"
        return False, "no local language model is installed"

    if capability == "ocr":
        from vision.ocr import get_ocr

        engine = get_ocr()
        return engine.available, (
            "" if engine.available else "no OCR engine is installed"
        )

    if capability == "vision":
        from perception.vision import local_vision

        return local_vision.available, (
            "" if local_vision.available else "OpenCV is not installed"
        )

    if capability == "speech":
        from perception.audio import speech

        return speech.available, (
            "" if speech.available else "no server-side speech provider is installed"
        )

    if capability in {"desktop_action", "compute"}:
        return True, ""

    return False, f"no local provider is known for '{capability}'"
