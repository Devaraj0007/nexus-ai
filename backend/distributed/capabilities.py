"""Capability and resource discovery (phase 14, steps 8, 9, 21, 22, 23).

Two directions, kept apart on purpose.

**Advertising.** `discover()` reads *this* machine and produces what it is
willing to say about itself. Everything it reports is a coarse fact about
hardware or an approved application key. It does not report window titles,
running process names, file paths, user names or anything else that answers a
question other than "can this computer take that job" (step 9).

**Requiring.** `required_for_tool` / `required_for_skill` derive what a task
*needs* from the registries that already know — the tool registry's category
and flags, and the skill's own manifest. Nothing is hand-declared, for the same
reason `workflows.toolmap` derives risk rather than believing it: the person
typing the requirement is guessing at a fact the registry already states, and a
task that under-declares its needs is a task that gets dispatched to a machine
that cannot run it.

Capability ids are a closed, dotted vocabulary. An open one would mean a device
could invent `filesystem.write.everything` and a controller matching on strings
would happily accept it.
"""

from __future__ import annotations

import logging
import platform
import shutil
from typing import Any

from distributed.models import DeviceCapability, ResourceSummary

log = logging.getLogger("nexus.distributed.capabilities")


class Capability:
    """The closed capability vocabulary (step 8)."""

    DESKTOP_CONTROL = "desktop.control"
    DESKTOP_OBSERVE = "desktop.observe"
    BROWSER = "browser"
    FILESYSTEM_READ = "filesystem.read"
    FILESYSTEM_WRITE = "filesystem.write"
    MICROPHONE = "microphone"
    CAMERA = "camera"
    GPU = "gpu"
    GPU_NVIDIA = "gpu.nvidia"
    CUDA = "cuda"
    PYTHON = "python"
    DOCKER = "docker"
    GIT = "git"
    NETWORK = "network"
    SKILLS = "skills"
    #: Application capabilities are `application.<key>` — the keys
    #: `automation.applications` already curates, never free text.
    APPLICATION_PREFIX = "application."

    ALL = frozenset(
        {
            DESKTOP_CONTROL, DESKTOP_OBSERVE, BROWSER, FILESYSTEM_READ, FILESYSTEM_WRITE,
            MICROPHONE, CAMERA, GPU, GPU_NVIDIA, CUDA, PYTHON, DOCKER, GIT, NETWORK, SKILLS,
        }
    )

    @staticmethod
    def valid(capability_id: str) -> bool:
        value = (capability_id or "").strip().lower()
        if value in Capability.ALL:
            return True
        if value.startswith(Capability.APPLICATION_PREFIX):
            return len(value) > len(Capability.APPLICATION_PREFIX)
        return False


#: Tool category -> the capabilities a device needs to run tools from it. Read
#: alongside the tool's own flags below; a category is the floor, not the whole
#: answer.
_CATEGORY_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "filesystem": (Capability.FILESYSTEM_READ,),
    "browser": (Capability.BROWSER,),
    "input": (Capability.DESKTOP_CONTROL,),
    "applications": (Capability.DESKTOP_CONTROL,),
    "observation": (Capability.DESKTOP_OBSERVE,),
    "system": (),
    "general": (),
}

#: Skill permission -> capability. The skill manifest vocabulary
#: (`skills.models.Permission`) and this one are separate deliberately: a
#: permission is what a user granted, a capability is what a machine has.
_PERMISSION_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "filesystem.read": (Capability.FILESYSTEM_READ,),
    "filesystem.write": (Capability.FILESYSTEM_READ, Capability.FILESYSTEM_WRITE),
    "browser.read": (Capability.BROWSER,),
    "browser.write": (Capability.BROWSER,),
    "desktop.control": (Capability.DESKTOP_CONTROL,),
    "network": (Capability.NETWORK,),
    "microphone": (Capability.MICROPHONE,),
    "camera": (Capability.CAMERA,),
}


# ---------------------------------------------------------------------------
# What a task needs
# ---------------------------------------------------------------------------


def required_for_tool(tool: str) -> list[str]:
    """Capabilities a device must advertise to run `tool`.

    An unregistered tool returns an impossible requirement rather than an empty
    one: "we know of no such tool" must not read as "it needs nothing".
    """
    from automation.registry import registry

    if not registry.has(tool):
        return ["unknown.tool"]

    spec = registry.get(tool)
    found: list[str] = list(_CATEGORY_CAPABILITIES.get(spec.category, ()))

    writes = spec.destructive or int(spec.permission_level) >= 1
    if spec.category == "filesystem" and writes and Capability.FILESYSTEM_WRITE not in found:
        found.append(Capability.FILESYSTEM_WRITE)
    if spec.external and Capability.NETWORK not in found:
        found.append(Capability.NETWORK)
    if spec.requires_focus and Capability.DESKTOP_CONTROL not in found:
        found.append(Capability.DESKTOP_CONTROL)

    return found


def required_for_skill(manifest: dict[str, Any]) -> list[str]:
    """Capabilities a device must advertise to run this skill (step 13).

    Derived from the manifest's permissions, its declared tools and the
    applications it names — all three, because a skill that declares no
    permissions can still name `open_application`, and a skill that names an
    application Nexus does not have on that machine cannot run there.
    """
    found: list[str] = [Capability.SKILLS]

    for raw in manifest.get("permissions", []) or []:
        for capability in _PERMISSION_CAPABILITIES.get(str(raw).strip().lower(), ()):
            if capability not in found:
                found.append(capability)

    for tool in manifest.get("tools", []) or []:
        for capability in required_for_tool(str(tool)):
            if capability == "unknown.tool":
                continue
            if capability not in found:
                found.append(capability)

    for application in manifest.get("applications", []) or []:
        key = str(application).strip().lower()
        if not key:
            continue
        capability = f"{Capability.APPLICATION_PREFIX}{key}"
        if capability not in found:
            found.append(capability)

    return found


def missing_on(device: Any, required: list[str]) -> list[str]:
    """Which of `required` the device does not currently advertise (step 11).

    "Advertised but unavailable" counts as missing. A device that lists
    `gpu.nvidia` with `available=false` is telling us the eGPU is unplugged, and
    treating the listing alone as a yes is how work gets sent into a machine
    that used to be able to run it.
    """
    return [c for c in required if not device.has_capability(c)]


# ---------------------------------------------------------------------------
# What this machine is
# ---------------------------------------------------------------------------


def _has(executable: str) -> bool:
    try:
        return shutil.which(executable) is not None
    except OSError:
        return False


def _gpu() -> dict[str, Any]:
    try:
        from automation.processes import _gpu_info

        return _gpu_info() or {"available": False}
    except Exception as exc:  # noqa: BLE001 - GPU discovery is optional
        log.debug("GPU discovery failed: %s", exc)
        return {"available": False}


def _installed_applications(limit: int = 40) -> list[str]:
    """Approved application keys present on this machine (step 22).

    The curated `KNOWN_APPS` keys only, and only the ones that actually
    resolve. Never a scan of Program Files: what is installed on a personal
    computer is a profile of its owner, and capability validation needs the
    approved subset, not an inventory.
    """
    try:
        from automation.applications import KNOWN_APPS, resolve_application
    except Exception:  # noqa: BLE001
        return []

    found: list[str] = []
    for definition in KNOWN_APPS:
        if len(found) >= limit:
            break
        try:
            if resolve_application(definition.key) is not None:
                found.append(definition.key)
        except Exception:  # noqa: BLE001 - one unresolvable app is not an error
            continue
    return found


def _writable_locations() -> list[str]:
    """Named locations a remote task may address on this device (step 21).

    Derived from the same `settings.workspace_roots` the policy engine enforces,
    so the advertisement cannot promise somewhere a task would then be refused.
    """
    from app.config import settings
    from automation.filesystem import NAMED_LOCATIONS, named_location

    found: list[str] = []
    roots = [str(r).lower() for r in settings.workspace_roots]
    for name in NAMED_LOCATIONS:
        try:
            resolved = str(named_location(name).resolve()).lower()
        except Exception:  # noqa: BLE001 - an unresolvable location is not offered
            continue
        if any(resolved == root or resolved.startswith(root + "\\") for root in roots):
            found.append(name)
    return found or ["sandbox"]


def discover_resources() -> ResourceSummary:
    """A coarse, safe snapshot of this machine's hardware (steps 9, 23)."""
    summary = ResourceSummary()

    try:
        from automation.processes import collect_system_stats

        stats = collect_system_stats(include_gpu=True)
    except Exception as exc:  # noqa: BLE001 - a device with no psutil still pairs
        log.debug("resource discovery failed: %s", exc)
        stats = {}

    memory = stats.get("memory") or {}
    disk = stats.get("disk") or {}
    gpu = stats.get("gpu") or {}

    cores = 0
    try:
        import os

        cores = os.cpu_count() or 0
    except Exception:  # noqa: BLE001
        cores = 0

    summary.cpu_cores = cores
    summary.cpu_percent = float(stats.get("cpu_percent", 0.0) or 0.0)
    summary.memory_total_gb = float(memory.get("total_gb", 0.0) or 0.0)
    summary.memory_available_gb = float(memory.get("available_gb", 0.0) or 0.0)
    summary.disk_total_gb = float(disk.get("total_gb", 0.0) or 0.0)
    summary.disk_free_gb = float(disk.get("free_gb", 0.0) or 0.0)

    if gpu.get("available"):
        summary.gpu_available = True
        summary.gpu_model = str(gpu.get("name", ""))
        # `nvidia-smi` answered, so the vendor is not a guess.
        summary.gpu_vendor = "NVIDIA"
        summary.vram_total_mb = float(gpu.get("memory_total_mb", 0.0) or 0.0)
        summary.vram_used_mb = float(gpu.get("memory_used_mb", 0.0) or 0.0)
        summary.cuda_available = _has("nvcc") or _has("nvidia-smi")

    summary.applications = _installed_applications()
    return summary


def discover(resources: ResourceSummary | None = None) -> list[DeviceCapability]:
    """What this machine is willing to advertise (step 8).

    Capabilities that depend on a user decision — microphone, camera — follow
    the existing settings rather than "the hardware exists". A camera being
    present is not consent to it being usable from another computer.
    """
    from app.config import settings

    resources = resources or discover_resources()
    found: list[DeviceCapability] = []

    def add(capability_id: str, **kwargs: Any) -> None:
        found.append(DeviceCapability(capability_id=capability_id, **kwargs))

    windows = platform.system() == "Windows"

    add(
        Capability.DESKTOP_OBSERVE,
        available=True,
        permissions=[],
        metadata={"platform": platform.system()},
    )
    add(
        Capability.DESKTOP_CONTROL,
        # Driving a desktop needs a desktop. `automation_mode` is reported as a
        # constraint rather than folded into availability, because test mode
        # narrows what the tools may *touch* — it does not stop them running,
        # and claiming otherwise would be advertising a refusal that will not
        # happen.
        available=windows,
        permissions=["desktop.control"],
        constraints={"automation_mode": settings.automation_mode.value},
    )
    add(Capability.BROWSER, available=True, permissions=["browser.read"])
    add(
        Capability.FILESYSTEM_READ,
        available=True,
        permissions=["filesystem.read"],
        # The named locations a remote task may reference (step 21). A device
        # states its own; nothing outside this list is addressable remotely.
        constraints={"locations": _writable_locations()},
    )
    add(
        Capability.FILESYSTEM_WRITE,
        available=True,
        permissions=["filesystem.write"],
        # In test mode this collapses to the sandbox, which is exactly what the
        # policy engine will enforce underneath. The advertisement and the
        # enforcement come from the same setting, so they cannot disagree.
        constraints={"locations": _writable_locations()},
    )
    add(Capability.NETWORK, available=True, permissions=["network"])
    add(
        Capability.SKILLS,
        available=True,
        metadata={"count": _enabled_skill_count()},
    )
    add(
        Capability.MICROPHONE,
        available=bool(settings.voice_enabled),
        permissions=["microphone"],
    )
    # No camera tool is registered anywhere in Nexus, so advertising the
    # capability because a webcam exists would be advertising something no task
    # could use. It is listed as unavailable rather than omitted, so a
    # controller sees an explicit "no" instead of an ambiguous absence.
    add(Capability.CAMERA, available=False, permissions=["camera"])

    add(Capability.PYTHON, available=True, metadata={"version": platform.python_version()})
    add(Capability.GIT, available=_has("git"))
    add(Capability.DOCKER, available=_has("docker"))

    if resources.gpu_available:
        add(
            Capability.GPU,
            available=True,
            metadata={"vendor": resources.gpu_vendor, "model": resources.gpu_model},
            constraints={"vram_total_mb": resources.vram_total_mb},
        )
        if resources.gpu_vendor.upper() == "NVIDIA":
            add(
                Capability.GPU_NVIDIA,
                available=True,
                # Safe descriptive metadata only. No API keys: the NVIDIA
                # provider key is a controller-side secret and has no business
                # in a capability advertisement (step 23).
                metadata={"vendor": "NVIDIA", "model": resources.gpu_model},
                constraints={"vram_total_mb": resources.vram_total_mb},
            )
        if resources.cuda_available:
            add(Capability.CUDA, available=True)

    for key in resources.applications:
        add(f"{Capability.APPLICATION_PREFIX}{key}", available=True)

    return found


def _enabled_skill_count() -> int:
    try:
        from skills.registry import registry

        return len(registry.enabled())
    except Exception:  # noqa: BLE001
        return 0


def advertisement() -> dict[str, Any]:
    """This device's full self-description, for a heartbeat or a pairing."""
    from app import version
    from distributed.identity import local

    resources = discover_resources()
    return {
        "device_id": local.device_id,
        "name": local.name,
        "platform": platform.system().lower(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "nexus_version": version.VERSION,
        "capabilities": [c.to_dict() for c in discover(resources)],
        "resource_summary": resources.to_dict(),
    }
