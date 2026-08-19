"""Build a Windows distribution of Nexus (phase 10.17).

Strategy, and why this one: Nexus is a Python backend plus a Next.js frontend
that both need to run against a *real* user session. Freezing it into a single
exe with PyInstaller fights every part of that — pywin32, uiautomation and
Playwright all resolve resources at runtime — so this produces a **portable
directory with an installer script** instead: the tested code, a pinned
dependency install, a launcher, and Start Menu / desktop shortcuts.

    .venv\\Scripts\\python.exe scripts\\package.py
    .venv\\Scripts\\python.exe scripts\\package.py --output D:\\dist

The result is a folder that can be zipped and copied to another Windows
machine. `install.bat` inside it creates the virtual environment, installs
dependencies, builds the frontend and creates shortcuts. `uninstall.bat`
removes the shortcuts and the environment, and deliberately leaves user data
alone unless `--purge` is passed.

No API key is ever written into the package: `.env.example` is copied,
`.env` never is, and the packager fails if it finds one.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

#: Copied into the distribution. Everything else is deliberately excluded.
INCLUDE = ["backend", "frontend", "scripts", "requirements.txt", ".env.example",
           "README.md", "CHANGELOG.md", "start_nexus.bat", "stop_nexus.bat"]

#: Never shipped: secrets, caches, build output, and the user's own data.
EXCLUDE_NAMES = {
    ".env", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".next",
    "data", ".git", "tsconfig.tsbuildinfo", ".integrity-key",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log"}


def _ignore(directory: str, names: list[str]) -> set[str]:
    ignored = {n for n in names if n in EXCLUDE_NAMES}
    ignored |= {n for n in names if Path(n).suffix in EXCLUDE_SUFFIXES}
    return ignored


INSTALL_BAT = r"""@echo off
setlocal
title Nexus installer

echo.
echo   Installing Nexus {version}
echo   ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo   Python 3.11+ is required and was not found on PATH.
  echo   Install it from https://python.org and run this again.
  pause & exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
  echo   Node.js 18+ is required and was not found on PATH.
  echo   Install it from https://nodejs.org and run this again.
  pause & exit /b 1
)

echo   [1/5] Creating the virtual environment...
if not exist ".venv" python -m venv .venv || (echo   Failed. & pause & exit /b 1)

echo   [2/5] Installing Python dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
.venv\Scripts\python.exe -m pip install -r requirements.txt --quiet || (echo   Failed. & pause & exit /b 1)

echo   [3/5] Installing the browser engine...
.venv\Scripts\python.exe -m playwright install chromium

echo   [4/5] Building the interface...
pushd frontend
call npm install --silent || (echo   Failed. & popd & pause & exit /b 1)
call npm run build || (echo   Failed. & popd & pause & exit /b 1)
popd

echo   [5/5] Creating shortcuts...
if not exist ".env" copy /y ".env.example" ".env" >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0shortcuts.ps1" -Action create -Target "%~dp0"

echo.
echo   ============================================
echo   Nexus is installed.
echo.
echo   Add your NVIDIA API key to .env, then launch
echo   Nexus from the Start Menu or start_nexus.bat.
echo.
echo   Without a key Nexus still runs: the deterministic
echo   fast path handles common commands with no model call.
echo.
.venv\Scripts\python.exe scripts\doctor.py
pause
"""

UNINSTALL_BAT = r"""@echo off
setlocal
title Uninstall Nexus

echo.
echo   Removing Nexus shortcuts and virtual environment.
echo   Your data in .\data (task history, memory, screenshots) is kept.
echo   Delete that folder yourself if you want it gone.
echo.
set /p CONFIRM="  Continue? [y/N] "
if /i not "%CONFIRM%"=="y" exit /b 0

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0shortcuts.ps1" -Action remove
if exist ".venv" rmdir /s /q ".venv"
if exist "frontend\node_modules" rmdir /s /q "frontend\node_modules"
if exist "frontend\.next" rmdir /s /q "frontend\.next"

echo.
echo   Nexus has been uninstalled.
pause
"""

SHORTCUTS_PS1 = r"""param(
  [ValidateSet("create", "remove")][string]$Action = "create",
  [string]$Target = ""
)

# Shortcuts only. This script never touches the registry, never installs a
# service, and never asks for elevation: Nexus runs with ordinary user
# privileges by design.

$startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Nexus.lnk"
$desktop = Join-Path ([Environment]::GetFolderPath("Desktop")) "Nexus.lnk"

if ($Action -eq "remove") {
  foreach ($path in @($startMenu, $desktop)) {
    if (Test-Path $path) { Remove-Item $path -Force; Write-Host "  removed $path" }
  }
  exit 0
}

if (-not $Target) { $Target = (Get-Location).Path }
$launcher = Join-Path $Target "start_nexus.bat"
if (-not (Test-Path $launcher)) {
  Write-Host "  start_nexus.bat not found at $launcher"
  exit 1
}

$shell = New-Object -ComObject WScript.Shell
foreach ($path in @($startMenu, $desktop)) {
  $link = $shell.CreateShortcut($path)
  $link.TargetPath = $launcher
  $link.WorkingDirectory = $Target
  $link.Description = "Nexus - AI desktop operating environment"
  $link.Save()
  Write-Host "  created $path"
}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Nexus for Windows")
    parser.add_argument("--output", default=str(ROOT / "dist"), help="output directory")
    parser.add_argument("--force", action="store_true", help="overwrite an existing build")
    args = parser.parse_args()

    from app.version import VERSION

    output = Path(args.output) / f"Nexus-{VERSION}"
    if output.exists():
        if not args.force:
            print(f"  {output} already exists. Use --force to overwrite.")
            return 1
        shutil.rmtree(output)
    output.mkdir(parents=True)

    print()
    print(f"  Packaging Nexus {VERSION}")
    print(f"  -> {output}")
    print()

    for name in INCLUDE:
        source = ROOT / name
        if not source.exists():
            print(f"    skip   {name} (not present)")
            continue
        destination = output / name
        if source.is_dir():
            shutil.copytree(source, destination, ignore=_ignore)
        else:
            shutil.copy2(source, destination)
        print(f"    copy   {name}")

    # Encoding matters here and is easy to get wrong. cmd.exe and Windows
    # PowerShell 5.1 both read a BOM-less file in the system ANSI codepage, so a
    # single non-ASCII character (an em dash, in the first version of this)
    # turns the script into a parse error on the target machine. Generated
    # scripts are therefore ASCII-only, and the .ps1 additionally carries a BOM.
    generated = {
        "install.bat": (INSTALL_BAT.replace("{version}", VERSION), "ascii"),
        "uninstall.bat": (UNINSTALL_BAT, "ascii"),
        "shortcuts.ps1": (SHORTCUTS_PS1, "utf-8-sig"),
    }
    for filename, (content, encoding) in generated.items():
        try:
            (output / filename).write_text(content, encoding=encoding)
        except UnicodeEncodeError as exc:
            print(f"\n  ABORTED: {filename} contains a character cmd.exe cannot read: {exc}")
            shutil.rmtree(output)
            return 1
    print("    write  install.bat, uninstall.bat, shortcuts.ps1")

    # A packaged secret would be shipped to whoever receives the zip.
    leaked = [p for p in output.rglob(".env")] + [p for p in output.rglob(".integrity-key")]
    if leaked:
        print()
        print(f"  ABORTED: the package contains {len(leaked)} secret file(s):")
        for path in leaked:
            print(f"    {path.relative_to(output)}")
        shutil.rmtree(output)
        return 1

    files = sum(1 for _ in output.rglob("*") if _.is_file())
    size_mb = sum(f.stat().st_size for f in output.rglob("*") if f.is_file()) / 1_048_576

    print()
    print(f"  Packaged {files} files, {size_mb:.1f} MB")
    print("  No .env and no integrity key are included — verified.")
    print()
    print("  To install on a target machine:")
    print(f"    1. copy {output.name}\\ across")
    print("    2. run install.bat")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
