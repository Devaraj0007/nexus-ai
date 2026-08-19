"""Developer Assistant skill (phase 13, step 16).

Project inspection, source reading, log inspection and opening an editor.

**There is no shell execution, and there is no way to add one.** The spec says
"do not provide unrestricted shell execution", and the reason this skill cannot
provide even *restricted* shell execution is structural: Nexus has no shell tool
in its registry, and a skill can only call registered tools. So "approved test
execution" is honoured the only way it can be here — by opening the project in
the editor for the developer to run tests themselves — and the limitation is
stated in the skill's own description rather than papered over with something
that looks like a test runner and is not.

Source reading is bounded: a file count cap, and `read_file`'s own size limit
underneath. Reading a whole repository into a skill result would be a good way
to move a secrets file into a log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from skills.base import Skill
from skills.context import SkillContext

#: Extensions worth reading as source. Anything else is listed, not opened.
SOURCE_EXTENSIONS = frozenset(
    {"py", "ts", "tsx", "js", "jsx", "json", "toml", "yaml", "yml", "md", "txt",
     "cfg", "ini", "html", "css", "sql", "sh", "bat"}
)

#: Never read, even when the extension looks like source. These are where a
#: credential lives, and this skill's output goes into an execution record.
NEVER_READ = frozenset(
    {".env", ".env.local", ".env.production", "credentials.json", "secrets.json",
     "id_rsa", ".npmrc", ".pypirc", ".netrc"}
)

MAX_FILES_READ = 8
MAX_CHARS_PER_FILE = 20_000


class DeveloperAssistantSkill(Skill):
    MANIFEST = {
        "name": "developer-assistant",
        "version": "1.0.0",
        "description": (
            "Inspect a project, read source and logs, and open it in an editor. "
            "Runs no shell commands — Nexus has no shell tool."
        ),
        "kind": "python",
        "entry_point": "skills.builtin.developer_assistant:DeveloperAssistantSkill",
        "permissions": ["filesystem.read", "desktop.control"],
        "tools": ["list_directory", "read_file", "open_application", "open_folder"],
        "dependencies": [],
        "nexus_version": ">=1.0",
        "applications": ["code"],
        "limits": {"max_runtime_seconds": 120, "max_tool_calls": 20},
        "author": "Nexus",
    }

    async def run(self, ctx: SkillContext) -> dict[str, Any]:
        location = str(ctx.inputs.get("location", "documents")).strip() or "documents"
        read_sources = bool(ctx.inputs.get("read_sources", False))
        wanted = [str(f) for f in (ctx.inputs.get("files") or [])][:MAX_FILES_READ]
        open_editor = bool(ctx.inputs.get("open_editor", False))

        listing = await ctx.call_tool("list_directory", location=location)
        if not listing:
            return {
                "inspected": False,
                "detail": f"could not inspect {location}: {listing.error}",
                "files": [],
                "sources": {},
            }

        entries = listing.data.get("entries") or listing.data.get("items") or []
        files: list[dict[str, Any]] = []
        for entry in entries[:200]:
            name = entry.get("name") if isinstance(entry, dict) else str(entry)
            name = str(name or "").strip()
            if not name:
                continue
            files.append(
                {
                    "name": name,
                    "is_dir": bool(entry.get("is_dir")) if isinstance(entry, dict) else False,
                    "extension": Path(name).suffix.lower().lstrip("."),
                }
            )

        sources: dict[str, str] = {}
        skipped: list[str] = []

        if read_sources:
            targets = wanted or [
                f["name"] for f in files
                if not f["is_dir"] and f["extension"] in SOURCE_EXTENSIONS
            ][:MAX_FILES_READ]

            for name in targets[:MAX_FILES_READ]:
                if Path(name).name.lower() in NEVER_READ:
                    skipped.append(name)
                    ctx.note(f"refused to read '{name}': it is a credential file")
                    continue
                if Path(name).suffix.lower().lstrip(".") not in SOURCE_EXTENSIONS:
                    skipped.append(name)
                    continue

                read = await ctx.call_tool("read_file", path=f"{location}/{name}")
                if read:
                    sources[name] = str(read.data.get("content", ""))[:MAX_CHARS_PER_FILE]
                else:
                    skipped.append(name)

        opened = False
        if open_editor:
            launched = await ctx.call_tool("open_application", name="code")
            opened = bool(launched)
            if opened:
                await ctx.call_tool("open_folder", location=location)
            else:
                ctx.note(f"could not open the editor: {launched.error}")

        return {
            "inspected": True,
            "location": location,
            "file_count": len(files),
            "directories": sum(1 for f in files if f["is_dir"]),
            "files": files[:100],
            "sources": sources,
            "skipped": skipped,
            "editor_opened": opened,
            # Said out loud in the result, not only in the docstring.
            "shell_execution": "unavailable: Nexus registers no shell tool",
        }

    async def verify(self, ctx: SkillContext, output: dict[str, Any]) -> dict[str, Any]:
        if not output.get("inspected"):
            return {"method": "filesystem", "verdict": "fail",
                    "detail": output.get("detail", "the project could not be inspected")}
        return {
            "method": "filesystem",
            "verdict": "pass",
            "detail": (
                f"{output.get('file_count', 0)} entries; "
                f"{len(output.get('sources') or {})} source file(s) read"
            ),
        }
