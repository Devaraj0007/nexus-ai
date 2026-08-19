"""File Organizer skill (phase 13, step 16).

Inspect a directory, classify what is in it, and — only when explicitly asked —
move files into an approved folder.

**Dry run is the default.** `apply` must be passed as `true`, and the skill
reports the plan either way. The spec asks for this and it is also the right
default independently: a skill that moves the user's files the first time it is
run, because they wanted to see what it would do, has done something
unrecoverable in response to curiosity.

Classification is by extension against a fixed table. That is dull on purpose —
this is the phase that defers ML, and "classify my files intelligently" is
exactly the kind of feature that would quietly become a model call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from skills.base import Skill
from skills.context import SkillContext

#: extension -> destination sub-folder.
CATEGORIES: dict[str, str] = {
    **{e: "Documents" for e in ("pdf", "doc", "docx", "txt", "md", "rtf", "odt")},
    **{e: "Spreadsheets" for e in ("csv", "xls", "xlsx", "ods", "tsv")},
    **{e: "Images" for e in ("png", "jpg", "jpeg", "gif", "bmp", "webp", "svg", "heic")},
    **{e: "Archives" for e in ("zip", "7z", "rar", "tar", "gz")},
    **{e: "Audio" for e in ("mp3", "wav", "flac", "m4a", "ogg")},
    **{e: "Video" for e in ("mp4", "mkv", "mov", "avi", "webm")},
    **{e: "Presentations" for e in ("ppt", "pptx", "odp")},
}

MAX_FILES = 100


class FileOrganizerSkill(Skill):
    MANIFEST = {
        "name": "file-organizer",
        "version": "1.0.0",
        "description": "Classify files in a folder and, on request, file them into subfolders.",
        "kind": "python",
        "entry_point": "skills.builtin.file_organizer:FileOrganizerSkill",
        "permissions": ["filesystem.read", "filesystem.write"],
        "tools": ["list_directory", "create_folder", "move_item"],
        "dependencies": [],
        "nexus_version": ">=1.0",
        "limits": {"max_runtime_seconds": 120, "max_tool_calls": 30},
        "author": "Nexus",
    }

    async def run(self, ctx: SkillContext) -> dict[str, Any]:
        source = str(ctx.inputs.get("location", "downloads")).strip() or "downloads"
        destination = str(ctx.inputs.get("destination", "documents")).strip() or "documents"
        apply_changes = ctx.inputs.get("apply") is True  # explicit, not truthy
        only = {
            str(e).lower().lstrip(".") for e in (ctx.inputs.get("extensions") or []) if str(e).strip()
        }

        listing = await ctx.call_tool("list_directory", location=source)
        if not listing:
            return {
                "dry_run": not apply_changes,
                "scanned": 0,
                "plan": [],
                "moved": [],
                "detail": f"could not read {source}: {listing.error}",
            }

        entries = listing.data.get("entries") or listing.data.get("items") or []
        plan: list[dict[str, str]] = []
        unclassified = 0

        for entry in entries[:MAX_FILES]:
            name = (
                entry.get("name")
                if isinstance(entry, dict)
                else (str(entry) if entry is not None else "")
            )
            name = str(name or "").strip()
            if not name:
                continue
            if isinstance(entry, dict) and entry.get("is_dir"):
                continue

            extension = Path(name).suffix.lower().lstrip(".")
            if only and extension not in only:
                continue

            category = CATEGORIES.get(extension)
            if category is None:
                unclassified += 1
                continue

            plan.append(
                {
                    "name": name,
                    "extension": extension,
                    "category": category,
                    "from": f"{source}/{name}",
                    "to": f"{destination}/{category}/{name}",
                }
            )

        result: dict[str, Any] = {
            "dry_run": not apply_changes,
            "scanned": len(entries),
            "classified": len(plan),
            "unclassified": unclassified,
            "plan": plan,
            "moved": [],
            "failed": [],
        }

        if not apply_changes:
            result["detail"] = (
                f"{len(plan)} file(s) would be filed. Pass apply=true to actually move them."
            )
            ctx.note("dry run: nothing was moved")
            return result

        # -- the applying path -------------------------------------------
        made: set[str] = set()
        for item in plan:
            category = item["category"]
            if category not in made:
                created = await ctx.call_tool(
                    "create_folder", name=category, location=destination
                )
                if not created:
                    result["failed"].append({**item, "error": created.error})
                    continue
                made.add(category)

            moved = await ctx.call_tool("move_item", source=item["from"], destination=item["to"])
            if moved:
                result["moved"].append(item)
            else:
                result["failed"].append({**item, "error": moved.error})

        result["detail"] = (
            f"{len(result['moved'])} moved, {len(result['failed'])} failed"
        )
        ctx.note(result["detail"])
        return result

    async def verify(self, ctx: SkillContext, output: dict[str, Any]) -> dict[str, Any]:
        if output.get("dry_run"):
            # A dry run's success is that it produced a plan and moved nothing.
            moved = output.get("moved") or []
            if moved:
                return {
                    "method": "dry_run",
                    "verdict": "fail",
                    "detail": "a dry run reported moved files, which must not happen",
                }
            return {
                "method": "dry_run",
                "verdict": "pass",
                "detail": f"planned {len(output.get('plan') or [])} move(s); nothing was moved",
            }

        failed = output.get("failed") or []
        moved = output.get("moved") or []
        if failed and not moved:
            return {"method": "filesystem", "verdict": "fail",
                    "detail": f"all {len(failed)} move(s) failed"}
        if failed:
            return {"method": "filesystem", "verdict": "uncertain",
                    "detail": f"{len(moved)} moved, {len(failed)} failed"}
        return {"method": "filesystem", "verdict": "pass",
                "detail": f"{len(moved)} file(s) filed"}
