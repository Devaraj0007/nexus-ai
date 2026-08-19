"""GPU capability and real inference measurement (phase 16, step 16.9).

Nexus does not bundle a local deep model, and this module does not pretend
otherwise. What it does is answer three questions honestly, from measurement
rather than assumption:

    is there a GPU here, and how much VRAM does it have?
    is there enough VRAM to host a model of a given size?
    how long does inference actually take, locally and remotely?

Detection tries three real sources in order — NVML (`pynvml`), the `nvidia-smi`
binary, and `torch.cuda` — and reports which one answered. A machine with none
of them gets `present=False` with the reason, which is a fact about this
machine, not a failure.

Latency is measured, never estimated. The local number comes from timing an
actual local perception pass over a real image; the remote number comes from
`intelligence.routing.usage`, which has been recording every NVIDIA call's
latency since phase 11. Where nothing has been measured yet, the answer is
`None` and the reason says so — an unmeasured latency reported as a number is
the most quietly damaging kind of invented result, because it looks like a
benchmark.

NVIDIA API calls are not made here. The provider abstraction in
`ai.nvidia_client` owns those, and this module reads its recorded usage.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("nexus.perception.gpu")

#: How long `nvidia-smi` may take before we stop waiting for it.
SMI_TIMEOUT_SECONDS = 5.0

#: Headroom a model needs beyond its own weights: activations, KV cache and
#: whatever the display is already using.
VRAM_HEADROOM_MB = 512


@dataclass
class GPUDevice:
    index: int = 0
    name: str = ""
    total_vram_mb: int = 0
    free_vram_mb: int | None = None
    utilisation_percent: int | None = None
    driver: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "total_vram_mb": self.total_vram_mb,
            "free_vram_mb": self.free_vram_mb,
            "utilisation_percent": self.utilisation_percent,
            "driver": self.driver,
        }


@dataclass
class GPUReport:
    present: bool = False
    #: nvml | nvidia-smi | torch | none
    detected_via: str = "none"
    devices: list[GPUDevice] = field(default_factory=list)
    reason: str = ""

    @property
    def total_vram_mb(self) -> int:
        return sum(d.total_vram_mb for d in self.devices)

    @property
    def free_vram_mb(self) -> int | None:
        values = [d.free_vram_mb for d in self.devices if d.free_vram_mb is not None]
        return sum(values) if values else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "detected_via": self.detected_via,
            "devices": [d.to_dict() for d in self.devices],
            "total_vram_mb": self.total_vram_mb,
            "free_vram_mb": self.free_vram_mb,
            "reason": self.reason,
        }


def _via_nvml() -> GPUReport | None:
    try:
        import pynvml  # type: ignore
    except Exception:  # noqa: BLE001 - optional
        return None
    try:
        pynvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001 - installed but no driver/GPU
        return GPUReport(present=False, detected_via="nvml", reason=str(exc)[:200])

    devices: list[GPUDevice] = []
    try:
        driver = str(pynvml.nvmlSystemGetDriverVersion())
        if isinstance(driver, bytes):  # pragma: no cover - older bindings
            driver = driver.decode()
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                utilisation = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:  # noqa: BLE001
                utilisation = None
            devices.append(
                GPUDevice(
                    index=index,
                    name=str(name),
                    total_vram_mb=int(memory.total / (1024 * 1024)),
                    free_vram_mb=int(memory.free / (1024 * 1024)),
                    utilisation_percent=utilisation,
                    driver=driver,
                )
            )
    except Exception as exc:  # noqa: BLE001
        return GPUReport(present=False, detected_via="nvml", reason=str(exc)[:200])
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass

    return GPUReport(
        present=bool(devices),
        detected_via="nvml",
        devices=devices,
        reason="" if devices else "NVML reported no devices",
    )


def _via_smi() -> GPUReport | None:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        # Fixed binary, fixed arguments, no shell. Nothing user-supplied
        # reaches this command line.
        completed = subprocess.run(  # noqa: S603 - fixed argv, shell=False
            [
                binary,
                "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=SMI_TIMEOUT_SECONDS,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return GPUReport(present=False, detected_via="nvidia-smi", reason=str(exc)[:200])

    if completed.returncode != 0:
        return GPUReport(
            present=False,
            detected_via="nvidia-smi",
            reason=(completed.stderr or "nvidia-smi failed").strip()[:200],
        )

    devices: list[GPUDevice] = []
    for line in completed.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            devices.append(
                GPUDevice(
                    index=int(parts[0]),
                    name=parts[1],
                    total_vram_mb=int(float(parts[2])),
                    free_vram_mb=int(float(parts[3])),
                    utilisation_percent=int(float(parts[4])),
                    driver=parts[5],
                )
            )
        except ValueError:
            continue

    return GPUReport(
        present=bool(devices),
        detected_via="nvidia-smi",
        devices=devices,
        reason="" if devices else "nvidia-smi listed no devices",
    )


def _via_torch() -> GPUReport | None:
    try:
        import torch  # type: ignore
    except Exception:  # noqa: BLE001 - optional
        return None
    try:
        if not torch.cuda.is_available():
            return GPUReport(
                present=False,
                detected_via="torch",
                reason="torch is installed but reports no CUDA device",
            )
        devices = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                GPUDevice(
                    index=index,
                    name=str(properties.name),
                    total_vram_mb=int(properties.total_memory / (1024 * 1024)),
                    free_vram_mb=None,
                    driver=str(getattr(torch.version, "cuda", "") or ""),
                )
            )
        return GPUReport(present=bool(devices), detected_via="torch", devices=devices)
    except Exception as exc:  # noqa: BLE001
        return GPUReport(present=False, detected_via="torch", reason=str(exc)[:200])


def detect(*, refresh: bool = False) -> GPUReport:
    """What GPU hardware this machine actually has.

    Cached, because NVML initialisation is not free and the hardware does not
    change while the process runs. `refresh=True` re-reads it.
    """
    global _cached
    if _cached is not None and not refresh:
        return _cached

    for probe in (_via_nvml, _via_smi, _via_torch):
        report = probe()
        if report is not None and report.present:
            _cached = report
            return report

    _cached = GPUReport(
        present=False,
        detected_via="none",
        reason=(
            "no NVIDIA GPU was detected: NVML, nvidia-smi and torch.cuda are all "
            "unavailable on this machine"
        ),
    )
    return _cached


_cached: GPUReport | None = None


def reset() -> None:
    """Drop the cached report (used by tests and after driver changes)."""
    global _cached
    _cached = None


@dataclass
class VRAMDecision:
    sufficient: bool
    required_mb: int
    available_mb: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sufficient": self.sufficient,
            "required_mb": self.required_mb,
            "available_mb": self.available_mb,
            "headroom_mb": VRAM_HEADROOM_MB,
            "reason": self.reason,
        }


def can_host(required_mb: int) -> VRAMDecision:
    """Whether a model of `required_mb` fits in the VRAM actually free now."""
    report = detect()
    needed = int(required_mb) + VRAM_HEADROOM_MB

    if not report.present:
        return VRAMDecision(
            sufficient=False,
            required_mb=needed,
            available_mb=None,
            reason=report.reason or "no GPU is present",
        )

    available = report.free_vram_mb
    if available is None:
        available = report.total_vram_mb
        basis = "total VRAM (free VRAM is not reported by this driver)"
    else:
        basis = "free VRAM"

    if available >= needed:
        return VRAMDecision(
            sufficient=True,
            required_mb=needed,
            available_mb=available,
            reason=f"{available} MB {basis} against {needed} MB required",
        )
    return VRAMDecision(
        sufficient=False,
        required_mb=needed,
        available_mb=available,
        reason=(
            f"only {available} MB {basis} against {needed} MB required "
            f"({required_mb} MB of weights plus {VRAM_HEADROOM_MB} MB headroom)"
        ),
    )


async def measure_local_inference(image_path: str | Path | None = None) -> dict[str, Any]:
    """Time a real local perception pass. Never a synthetic number.

    Uses the local region-proposal vision pass over a real image — a screenshot
    if none is given. Returns `latency_ms: None` when nothing could be run,
    with the reason, rather than a plausible-looking figure.
    """
    from perception.vision import local_vision

    if not local_vision.available:
        return {
            "measured": False,
            "latency_ms": None,
            "device": "cpu",
            "reason": "OpenCV is not installed, so no local inference could be timed",
        }

    path = Path(image_path) if image_path else None
    if path is None:
        try:
            from automation.screen import observer

            shot = await observer.capture()
            path = Path(shot.path)
        except Exception as exc:  # noqa: BLE001
            return {
                "measured": False,
                "latency_ms": None,
                "device": "cpu",
                "reason": f"no image to measure against: {exc}"[:200],
            }

    started = time.perf_counter()
    result = await local_vision.analyse(path)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    if not result.available:
        return {
            "measured": False,
            "latency_ms": None,
            "device": "cpu",
            "reason": result.reason,
        }

    return {
        "measured": True,
        "latency_ms": elapsed_ms,
        # Truthful: this pass is OpenCV on the CPU. It is not GPU inference,
        # and calling it that because a GPU happens to be present would be a
        # fabricated benchmark.
        "device": "cpu",
        "model": result.source,
        "image": str(path),
        "regions": result.content.get("region_count", 0),
    }


def remote_inference_latency() -> dict[str, Any]:
    """Measured NVIDIA latency, from calls that actually happened."""
    from intelligence.routing import usage

    recorded = usage.get("nvidia")
    if recorded is None or recorded.calls == 0:
        return {
            "measured": False,
            "latency_ms": None,
            "calls": 0,
            "reason": "no NVIDIA inference has been performed in this process yet",
        }
    return {
        "measured": True,
        "latency_ms": recorded.average_latency_ms,
        "last_latency_ms": recorded.last_latency_ms,
        "calls": recorded.calls,
        "failure_rate": recorded.failure_rate,
        "model": recorded.last_model,
    }


async def report() -> dict[str, Any]:
    """The whole picture: hardware, local timing, remote timing."""
    hardware = detect()
    return {
        "gpu": hardware.to_dict(),
        "local_inference": await measure_local_inference(),
        "remote_inference": remote_inference_latency(),
        "nvidia_provider": _provider_status(),
    }


def _provider_status() -> dict[str, Any]:
    """Whether the NVIDIA provider is configured. Never reveals the key."""
    from app.config import settings

    return {
        "configured": settings.ai_configured,
        "model": settings.nvidia_model,
        "vision_model": settings.nvidia_vision_model,
    }
