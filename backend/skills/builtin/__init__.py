"""The built-in skills (phase 13, step 16).

Six working skills, shipped in-tree. They are `TRUSTED` because they were
reviewed with the rest of the codebase — not because being built in confers
anything by itself — and they are held to exactly the same rules as any external
skill: a manifest that must validate, declared tools they may not exceed, and
every machine action through `ctx.call_tool`.

They are also the honest test of Pillar 5. If a built-in needed a private path
into Nexus that an external skill could not have, the platform would not be
extensible; it would have a privileged tier and an unprivileged one. None of
them do. Each is a `Skill` subclass with a manifest, which is the same shape a
third-party author writes.

What they deliberately do not do:

* **Developer Assistant runs no shell.** There is no shell tool to call.
* **File Organizer defaults to a dry run.** Moving files is opt-in per call.
* **Job Research never applies for anything.** It reads and reports.
* **System Monitor is read-only** and reports GPU as unavailable when it is,
  rather than substituting a zero.
"""

from __future__ import annotations

from skills.builtin.browser_research import BrowserResearchSkill
from skills.builtin.developer_assistant import DeveloperAssistantSkill
from skills.builtin.document_generator import DocumentGeneratorSkill
from skills.builtin.file_organizer import FileOrganizerSkill
from skills.builtin.job_research import JobResearchSkill
from skills.builtin.system_monitor import SystemMonitorSkill

#: Registered in this order at startup, so a skill that another composes with is
#: installed first.
BUILTIN_SKILLS = [
    SystemMonitorSkill,
    BrowserResearchSkill,
    DocumentGeneratorSkill,
    FileOrganizerSkill,
    DeveloperAssistantSkill,
    JobResearchSkill,
]

__all__ = [
    "BUILTIN_SKILLS",
    "BrowserResearchSkill",
    "DeveloperAssistantSkill",
    "DocumentGeneratorSkill",
    "FileOrganizerSkill",
    "JobResearchSkill",
    "SystemMonitorSkill",
]
