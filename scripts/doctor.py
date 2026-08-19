"""nexus doctor — run the system diagnostics from a terminal.

    .venv\\Scripts\\python.exe scripts\\doctor.py
    .venv\\Scripts\\python.exe scripts\\doctor.py --json
    .venv\\Scripts\\python.exe scripts\\doctor.py --only nvidia,screen

Exits non-zero when a blocking problem is found, so it is usable as a CI or
pre-launch gate. Warnings do not fail the run: an install without Tesseract is
a smaller Nexus, not a broken one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


async def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus system diagnostic")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--only", default="", help="comma-separated check names")
    args = parser.parse_args()

    from app import diagnostics

    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    report = await diagnostics.run(only)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.render())

    return 0 if report.ready else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
