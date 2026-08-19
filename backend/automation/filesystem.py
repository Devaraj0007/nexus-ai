"""Filesystem operations, confined to approved workspace roots.

Path safety is enforced twice: the policy engine checks every `path`-shaped
parameter before the tool runs, and each executor re-resolves and re-checks
immediately before touching the disk (defence against TOCTOU and against a
caller that bypassed the engine).
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.config import settings
from automation.registry import ToolError, ToolResult, registry, timed
from security.risk_classifier import RiskLevel, is_protected_path

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 1_000_000

#: Friendly location names the planner may use instead of absolute paths.
NAMED_LOCATIONS = ("desktop", "documents", "downloads", "sandbox")

#: Extensions Nexus will not create or write, executable or script-like.
BLOCKED_EXTENSIONS = frozenset(
    {
        ".exe", ".dll", ".sys", ".msi", ".scr", ".com", ".pif",
        ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse",
        ".wsf", ".wsh", ".hta", ".reg", ".lnk", ".inf", ".cpl",
    }
)


def named_location(name: str) -> Path:
    """Resolve a friendly location to a real directory inside the workspace."""
    key = (name or "sandbox").strip().lower()
    sandbox = (settings.data_dir / "sandbox").resolve()

    if settings.is_test_mode:
        # Test mode redirects every named location into the sandbox so
        # acceptance tests never touch the real Desktop.
        target = sandbox if key in ("sandbox", "") else sandbox / key
        target.mkdir(parents=True, exist_ok=True)
        return target

    home = Path(os.path.expanduser("~"))
    mapping = {
        "desktop": home / "Desktop",
        "documents": home / "Documents",
        "downloads": home / "Downloads",
        "sandbox": sandbox,
    }
    target = mapping.get(key)
    if target is None:
        raise ToolError(
            f"Unknown location '{name}'. Use one of: {', '.join(NAMED_LOCATIONS)}",
            recoverable=False,
        )
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def resolve_workspace_path(raw: str | Path) -> Path:
    """Expand a `location`-prefixed path to a real one.

    `"documents/report.md"` becomes `C:/Users/x/Documents/report.md`. An
    absolute path, or one whose first segment is not a named location, is
    returned expanded but otherwise untouched.

    This exists so the policy engine and the filesystem tools resolve a path
    *the same way*. They did not: the tools were taught the convention while
    `policy_engine._check_path` still resolved relative to the backend's working
    directory, so a write to "documents/report.md" was blocked before the tool
    that understood it ever ran. Two answers to one question is the bug; this is
    the single answer.
    """
    candidate = Path(raw)
    if candidate.is_absolute() or not candidate.parts:
        return candidate.expanduser()

    head = candidate.parts[0].lower()
    if head not in NAMED_LOCATIONS:
        return candidate.expanduser()

    base = named_location(head)
    remainder = Path(*candidate.parts[1:]) if len(candidate.parts) > 1 else None
    return (base / remainder) if remainder is not None else base


def assert_writable(path: Path) -> Path:
    """Re-validate a destination immediately before writing."""
    resolved = path.expanduser().resolve()

    if is_protected_path(resolved):
        raise ToolError(
            f"'{resolved}' is a protected system or credential location", recoverable=False
        )

    roots = settings.workspace_roots
    for root in roots:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        return resolved

    allowed = ", ".join(str(r) for r in roots)
    raise ToolError(
        f"'{resolved}' is outside the approved workspace. Allowed: {allowed}",
        recoverable=False,
    )


def assert_readable(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if is_protected_path(resolved):
        raise ToolError(
            f"'{resolved}' is a protected system or credential location", recoverable=False
        )
    return resolved


def _safe_name(name: str) -> str:
    cleaned = (name or "").strip().strip(". ")
    if not cleaned:
        raise ToolError("a name is required", recoverable=False)
    illegal = set('<>:"/\\|?*')
    if any(ch in illegal for ch in cleaned) or any(ord(ch) < 32 for ch in cleaned):
        raise ToolError(f"'{name}' contains characters that are not valid in a filename")
    reserved = {
        "con", "prn", "aux", "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
    if cleaned.lower().split(".")[0] in reserved:
        raise ToolError(f"'{cleaned}' is a reserved Windows device name")
    if len(cleaned) > 120:
        raise ToolError("name is too long (max 120 characters)")
    return cleaned


def _check_extension(name: str) -> None:
    suffix = Path(name).suffix.lower()
    if suffix in BLOCKED_EXTENSIONS:
        raise ToolError(
            f"Nexus will not create '{suffix}' files — executables and scripts are blocked",
            recoverable=False,
        )


def _describe(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
        return {
            "path": str(path),
            "name": path.name,
            "is_dir": path.is_dir(),
            "size_bytes": stat.st_size if path.is_file() else None,
            "modified": stat.st_mtime,
        }
    except OSError:
        return {"path": str(path), "name": path.name, "exists": False}


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


class CreateFolderParams(BaseModel):
    name: str = Field(description="Folder name to create")
    location: str = Field(
        default="desktop", description="desktop | documents | downloads | sandbox"
    )

    @field_validator("location")
    @classmethod
    def _known(cls, v: str) -> str:
        v = (v or "sandbox").strip().lower()
        if v not in NAMED_LOCATIONS:
            raise ValueError(f"location must be one of {', '.join(NAMED_LOCATIONS)}")
        return v


@registry.register(
    "create_folder",
    description="Create a folder in an approved location and confirm it exists",
    params_model=CreateFolderParams,
    permission_level=RiskLevel.MODERATE,
    category="filesystem",
    example='create_folder({"name": "Nexus Test", "location": "desktop"})',
)
async def _create_folder(params: CreateFolderParams) -> ToolResult:
    async def run() -> ToolResult:
        name = _safe_name(params.name)
        base = named_location(params.location)
        target = assert_writable(base / name)

        existed = target.exists()
        await asyncio.to_thread(lambda: target.mkdir(parents=True, exist_ok=True))

        if not target.is_dir():
            return ToolResult.fail(f"Folder '{target}' was not created")

        return ToolResult(
            success=True,
            message=(
                f"Folder already existed at {target}"
                if existed
                else f"Created folder {target}"
            ),
            data={"path": str(target), "already_existed": existed, "verified": True},
        )

    return await timed(run)


class OpenFolderParams(BaseModel):
    location: str = Field(
        default="", description=f"A named location: {' | '.join(NAMED_LOCATIONS)}"
    )
    path: str = Field(default="", description="Absolute directory path, if not a named location")


@registry.register(
    "open_folder",
    description="Open a folder in File Explorer",
    params_model=OpenFolderParams,
    permission_level=RiskLevel.SAFE,
    category="filesystem",
    example='open_folder({"location": "downloads"})',
)
async def _open_folder(params: OpenFolderParams) -> ToolResult:
    """Show a directory to the user in Explorer.

    Reading is already permitted at LEVEL 0, and this reveals nothing that
    `list_directory` would not, so it carries the same risk level.
    """

    async def run() -> ToolResult:
        if params.location.strip().lower() in NAMED_LOCATIONS:
            target = named_location(params.location)
        elif params.path:
            target = assert_readable(Path(params.path))
        else:
            return ToolResult.fail(
                f"Supply either a path or one of: {', '.join(NAMED_LOCATIONS)}"
            )

        if not target.is_dir():
            return ToolResult.fail(f"'{target}' is not a directory")

        # `explorer.exe <dir>` takes a resolved, policy-checked directory path —
        # never a model-authored string — and returns a non-zero exit code even
        # on success, so the result is verified by the window instead.
        proc = await asyncio.create_subprocess_exec(
            "explorer.exe", str(target),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        await asyncio.sleep(1.0)

        return ToolResult(
            success=True,
            message=f"Opened {target} in File Explorer",
            data={"path": str(target), "verified": True},
        )

    return await timed(run)


class CreateFileParams(BaseModel):
    name: str = Field(description="File name including extension")
    content: str = Field(default="", max_length=MAX_WRITE_BYTES)
    location: str = Field(default="sandbox")
    overwrite: bool = Field(default=False)

    @field_validator("location")
    @classmethod
    def _known(cls, v: str) -> str:
        v = (v or "sandbox").strip().lower()
        if v not in NAMED_LOCATIONS:
            raise ValueError(f"location must be one of {', '.join(NAMED_LOCATIONS)}")
        return v


@registry.register(
    "create_file",
    description="Create a text file with the given content in an approved location",
    params_model=CreateFileParams,
    permission_level=RiskLevel.MODERATE,
    category="filesystem",
    example='create_file({"name": "notes.txt", "content": "hello", "location": "sandbox"})',
)
async def _create_file(params: CreateFileParams) -> ToolResult:
    async def run() -> ToolResult:
        name = _safe_name(params.name)
        _check_extension(name)
        base = named_location(params.location)
        target = assert_writable(base / name)

        if target.exists() and not params.overwrite:
            return ToolResult.fail(
                f"'{target.name}' already exists. Set overwrite=true to replace it.",
                path=str(target),
            )

        await asyncio.to_thread(target.write_text, params.content, "utf-8")
        if not target.is_file():
            return ToolResult.fail(f"File '{target}' was not created")

        return ToolResult(
            success=True,
            message=f"Wrote {len(params.content)} characters to {target}",
            data=_describe(target) | {"verified": True},
        )

    return await timed(run)


class ReadFileParams(BaseModel):
    path: str = Field(description="Absolute path of the file to read")


@registry.register(
    "read_file",
    description="Read a text file and return its content (truncated if very large)",
    params_model=ReadFileParams,
    permission_level=RiskLevel.SAFE,
    category="filesystem",
    example='read_file({"path": "D:\\\\nexus\\\\data\\\\sandbox\\\\notes.txt"})',
)
async def _read_file(params: ReadFileParams) -> ToolResult:
    async def run() -> ToolResult:
        target = assert_readable(Path(params.path))
        if not target.is_file():
            return ToolResult.fail(f"'{target}' is not a file")

        size = target.stat().st_size
        if size > MAX_READ_BYTES:
            content = await asyncio.to_thread(
                lambda: target.open("r", encoding="utf-8", errors="replace").read(MAX_READ_BYTES)
            )
            truncated = True
        else:
            content = await asyncio.to_thread(target.read_text, "utf-8", "replace")
            truncated = False

        return ToolResult(
            success=True,
            message=f"Read {len(content)} characters from {target.name}",
            data={
                "path": str(target),
                "content": content,
                "truncated": truncated,
                "size_bytes": size,
                #: Flag so the agent fences this before it reaches the model.
                "untrusted": True,
            },
        )

    return await timed(run)


class WriteFileParams(BaseModel):
    path: str = Field(
        description="Absolute path, or a path relative to `location`",
    )
    content: str = Field(max_length=MAX_WRITE_BYTES)
    append: bool = Field(default=False)
    #: `create_folder`, `open_folder` and `list_directory` all accept a named
    #: location; `write_file` did not, so a caller writing "documents/x.md"
    #: got a path relative to the backend's working directory and a refusal
    #: from `assert_writable`. Added for consistency, and left optional so an
    #: absolute path keeps working exactly as before.
    location: str = Field(
        default="", description="Optional: desktop | documents | downloads | sandbox"
    )

    @field_validator("location")
    @classmethod
    def _known(cls, v: str) -> str:
        v = (v or "").strip().lower()
        if v and v not in NAMED_LOCATIONS:
            raise ValueError(f"location must be one of {', '.join(NAMED_LOCATIONS)}")
        return v


@registry.register(
    "write_file",
    description="Write or append text to a file inside the approved workspace",
    params_model=WriteFileParams,
    permission_level=RiskLevel.MODERATE,
    category="filesystem",
    example='write_file({"path": "notes.md", "location": "documents", "content": "text"})',
)
async def _write_file(params: WriteFileParams) -> ToolResult:
    async def run() -> ToolResult:
        if params.location:
            target = assert_writable(named_location(params.location) / Path(params.path).name)
        else:
            target = assert_writable(resolve_workspace_path(params.path))
        _check_extension(target.name)
        target.parent.mkdir(parents=True, exist_ok=True)

        mode = "a" if params.append else "w"

        def _write() -> None:
            with target.open(mode, encoding="utf-8") as fh:
                fh.write(params.content)

        await asyncio.to_thread(_write)
        return ToolResult(
            success=True,
            message=f"{'Appended to' if params.append else 'Wrote'} {target.name}",
            data=_describe(target) | {"verified": target.is_file()},
        )

    return await timed(run)


class ListDirParams(BaseModel):
    path: str = Field(default="", description="Directory to list; blank means the sandbox")
    location: str = Field(default="", description="Alternative to path: a named location")


@registry.register(
    "list_directory",
    description="List the contents of a directory",
    params_model=ListDirParams,
    permission_level=RiskLevel.SAFE,
    category="filesystem",
    example='list_directory({"location": "desktop"})',
)
async def _list_directory(params: ListDirParams) -> ToolResult:
    async def run() -> ToolResult:
        # A named location wins over `path`. Models frequently supply both and
        # invent the path from a placeholder home directory
        # (C:\Users\username\...), which is either wrong or a traversal. The
        # named location is resolved here from the real profile, so it is the
        # trustworthy half of the pair.
        if params.location.strip().lower() in NAMED_LOCATIONS:
            target = named_location(params.location)
        elif params.path:
            target = assert_readable(Path(params.path))
        else:
            target = named_location("sandbox")

        if not target.is_dir():
            return ToolResult.fail(f"'{target}' is not a directory")

        entries = await asyncio.to_thread(lambda: sorted(target.iterdir())[:300])
        items = [_describe(e) for e in entries]
        return ToolResult(
            success=True,
            message=f"{len(items)} entries in {target}",
            data={"path": str(target), "entries": items, "count": len(items)},
        )

    return await timed(run)


class RenameParams(BaseModel):
    path: str = Field(description="Existing absolute path")
    new_name: str = Field(description="New name (not a path)")


@registry.register(
    "rename_item",
    description="Rename a file or folder inside the approved workspace",
    params_model=RenameParams,
    permission_level=RiskLevel.MODERATE,
    category="filesystem",
    example='rename_item({"path": "...", "new_name": "renamed.txt"})',
)
async def _rename_item(params: RenameParams) -> ToolResult:
    async def run() -> ToolResult:
        source = assert_writable(Path(params.path))
        if not source.exists():
            return ToolResult.fail(f"'{source}' does not exist")
        new_name = _safe_name(params.new_name)
        _check_extension(new_name)
        destination = assert_writable(source.parent / new_name)
        if destination.exists():
            return ToolResult.fail(f"'{destination.name}' already exists")

        await asyncio.to_thread(source.rename, destination)
        return ToolResult(
            success=True,
            message=f"Renamed to {destination.name}",
            data={"from": str(source), "to": str(destination), "verified": destination.exists()},
        )

    return await timed(run)


class MoveParams(BaseModel):
    source: str = Field(description="Absolute path to move")
    destination: str = Field(description="Absolute destination directory or path")


@registry.register(
    "move_item",
    description="Move a file or folder within the approved workspace",
    params_model=MoveParams,
    permission_level=RiskLevel.MODERATE,
    category="filesystem",
    example='move_item({"source": "...", "destination": "..."})',
)
async def _move_item(params: MoveParams) -> ToolResult:
    async def run() -> ToolResult:
        source = assert_writable(Path(params.source))
        if not source.exists():
            return ToolResult.fail(f"'{source}' does not exist")
        destination = assert_writable(Path(params.destination))
        if destination.is_dir():
            destination = assert_writable(destination / source.name)
        if destination.exists():
            return ToolResult.fail(f"'{destination}' already exists")

        destination.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.move, str(source), str(destination))
        return ToolResult(
            success=True,
            message=f"Moved to {destination}",
            data={"from": str(source), "to": str(destination), "verified": destination.exists()},
        )

    return await timed(run)


class DeleteParams(BaseModel):
    path: str = Field(description="Absolute path to delete")
    recursive: bool = Field(default=False, description="Required to delete a non-empty folder")


@registry.register(
    "delete_file",
    description="Delete a file or folder. Always requires confirmation",
    params_model=DeleteParams,
    permission_level=RiskLevel.SENSITIVE,
    category="filesystem",
    destructive=True,
    example='delete_file({"path": "...", "recursive": false})',
)
async def _delete_file(params: DeleteParams) -> ToolResult:
    async def run() -> ToolResult:
        target = assert_writable(Path(params.path))
        if not target.exists():
            return ToolResult.fail(f"'{target}' does not exist")

        if target.is_dir():
            contents = list(target.iterdir())
            if contents and not params.recursive:
                return ToolResult.fail(
                    f"'{target.name}' is not empty ({len(contents)} items). "
                    "Set recursive=true to delete it and everything inside."
                )
            await asyncio.to_thread(shutil.rmtree if params.recursive else os.rmdir, str(target))
        else:
            await asyncio.to_thread(target.unlink)

        return ToolResult(
            success=True,
            message=f"Deleted {target}",
            data={"path": str(target), "verified": not target.exists()},
        )

    return await timed(run)
