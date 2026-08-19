"""Backend lint (phase 10.15).

pyflakes finds the things that actually break — unused imports, undefined
names, shadowed definitions — without the style opinions that make a linter
something people disable.

It has one gap for this codebase: it does not honour `# noqa`, and Nexus has
several imports that exist purely for their side effects. `import automation`
registers every tool; `import numpy` inside a try block proves OpenCV's
dependency is importable before capability is claimed. Removing those would be
a bug, so this wrapper drops findings on lines the author marked.

    .venv\\Scripts\\python.exe scripts\\lint.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if not PYTHON.exists():
    PYTHON = Path(sys.executable)

# Every backend package, kept complete on purpose: the list had fallen behind
# by four packages, so the script was reporting "clean" over code it had never
# read. A linter that silently skips half the tree is worse than no linter.
PACKAGES = [
    "app", "agent", "agents", "ai", "automation", "distributed", "intelligence",
    "kernel", "memory", "security", "skills", "vision", "voice", "workflows",
    "tests",
]

#: pyflakes output: path:line:col: message
_FINDING = re.compile(r"^(?P<path>.+?):(?P<line>\d+):\d+: (?P<message>.+)$")


def _is_suppressed(path: Path, line_number: int) -> bool:
    """True when the author marked that line, or the line above it, `# noqa`."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for index in (line_number - 1, line_number - 2):
        if 0 <= index < len(lines) and "noqa" in lines[index]:
            return True
    return False


def main() -> int:
    try:
        proc = subprocess.run(  # noqa: S603 - fixed command
            [str(PYTHON), "-m", "pyflakes", *PACKAGES],
            cwd=BACKEND,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except FileNotFoundError:
        print("  pyflakes is not installed: pip install pyflakes")
        return 1

    findings: list[str] = []
    for raw in (proc.stdout or "").splitlines():
        match = _FINDING.match(raw.strip())
        if match is None:
            if raw.strip():
                findings.append(raw.strip())
            continue
        path = BACKEND / match.group("path")
        if _is_suppressed(path, int(match.group("line"))):
            continue
        findings.append(raw.strip())

    if findings:
        print(f"  {len(findings)} lint finding(s):")
        for finding in findings:
            print(f"    {finding}")
        return 1

    print(f"  clean — {len(PACKAGES)} packages, no unused imports or undefined names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
