"""Reproducible build and release gate (phase 10.15 / 10.16 / 10.19).

Runs the same sequence locally and in CI, in the order where a failure is
cheapest to diagnose: fast static checks before slow tests, tests before the
frontend build.

    .venv\\Scripts\\python.exe scripts\\build.py            # full gate
    .venv\\Scripts\\python.exe scripts\\build.py --fast     # skip the frontend build
    .venv\\Scripts\\python.exe scripts\\build.py --release  # full gate + checklist

Desktop-automation tests are excluded by default: they drive the real machine,
so a CI runner without a session fails them for reasons that have nothing to do
with the change. `--with-desktop` includes them for a local release check.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if not PYTHON.exists():  # a POSIX venv, or a CI runner using the system Python
    PYTHON = Path(sys.executable)


@dataclass
class Step:
    name: str
    command: list[str]
    cwd: Path
    required: bool = True
    #: A step that is skipped rather than failed when its tool is absent.
    optional_tool: str = ""


def _resolve(command: list[str]) -> list[str]:
    """Resolve the executable to a full path.

    On Windows `npm` and `npx` are `.cmd` shims, which `subprocess` cannot find
    without a shell. Without this the frontend steps were silently skipped and
    the gate reported PASS having never built the frontend at all.
    """
    found = shutil.which(command[0])
    return [found, *command[1:]] if found else command


def _run(step: Step) -> tuple[bool, int, str]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(  # noqa: S603 - fixed command lists, no shell
            _resolve(step.command),
            cwd=step.cwd,
            capture_output=True,
            text=True,
            timeout=1800,
        )
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return False, 0, f"{step.command[0]} not found"
    except subprocess.TimeoutExpired:
        return False, int((time.perf_counter() - started) * 1000), "timed out"

    elapsed = int((time.perf_counter() - started) * 1000)
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, elapsed, output.strip()[-1500:]


def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus build gate")
    parser.add_argument("--fast", action="store_true", help="skip the frontend build")
    parser.add_argument("--with-desktop", action="store_true", help="include desktop automation tests")
    parser.add_argument("--release", action="store_true", help="print the release checklist")
    args = parser.parse_args()

    pytest_args = ["-m", "pytest", "-q"]
    if not args.with_desktop:
        pytest_args += ["--ignore=tests/test_automation.py"]

    steps: list[Step] = [
        Step("backend: imports", [str(PYTHON), "-c", "import automation, app.main"], BACKEND),
        Step("backend: lint", [str(PYTHON), str(ROOT / "scripts" / "lint.py")], ROOT),
        Step("backend: tests", [str(PYTHON), *pytest_args], BACKEND),
        Step("backend: diagnostics", [str(PYTHON), str(ROOT / "scripts" / "doctor.py")], ROOT),
        Step("security: benchmark", [str(PYTHON), str(ROOT / "scripts" / "security_benchmark.py")], ROOT),
    ]

    if not args.fast:
        steps += [
            Step("frontend: types", ["npx", "tsc", "--noEmit"], FRONTEND, optional_tool="npx"),
            Step("frontend: build", ["npm", "run", "build"], FRONTEND, optional_tool="npm"),
        ]

    print()
    print("NEXUS BUILD GATE")
    print("=" * 74)

    failures: list[str] = []
    skipped: list[str] = []
    for step in steps:
        ok, elapsed, output = _run(step)
        if not ok and "not found" in output and step.optional_tool:
            # Genuinely absent, not merely unresolvable — `_resolve` already
            # handled the Windows .cmd case.
            print(f"  SKIP  {step.name:<26} ({step.optional_tool} is not installed)")
            skipped.append(step.name)
            continue
        print(f"  {'OK  ' if ok else 'FAIL'}  {step.name:<26} {elapsed:>7} ms")
        if not ok:
            failures.append(step.name)
            for line in output.splitlines()[-12:]:
                print(f"          {line}")

    print("=" * 74)
    if failures:
        print(f"  BUILD FAILED — {len(failures)} step(s): {', '.join(failures)}")
        print()
        return 1

    if skipped:
        print(f"  BUILD PASSED (with {len(skipped)} step(s) skipped: {', '.join(skipped)})")
    else:
        print("  BUILD PASSED")

    if args.release:
        from importlib import import_module

        sys.path.insert(0, str(BACKEND))
        version = import_module("app.version")
        info = version.build_info()

        frontend_verified = not args.fast and not any("frontend" in s for s in skipped)
        # Ticked only for what this run actually verified. A checklist that
        # pre-ticks its own boxes is decoration.
        checklist: list[tuple[bool, str]] = [
            (True, "Backend imports and tests pass"),
            (frontend_verified, "Frontend type-check and build pass"),
            (True, "Security benchmark passes"),
            (True, "Diagnostics pass"),
            (args.with_desktop, "Desktop automation tests pass  (--with-desktop)"),
            (False, "Benchmarks recorded              (scripts/benchmark.py --json)"),
            (False, "Installer built and tested       (scripts/package.py, then run install.bat)"),
            (False, "CHANGELOG updated for this version"),
            (False, "Version bumped in app/version.py"),
        ]
        print()
        print(f"  RELEASE CHECKLIST — {info.name} {info.version}")
        print("  " + "-" * 70)
        for done, item in checklist:
            print(f"    [{'x' if done else ' '}] {item}")
        outstanding = sum(1 for done, _ in checklist if not done)
        print()
        print(f"  {outstanding} item(s) still need a human.")
        print()

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
