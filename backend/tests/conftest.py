from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import automation  # noqa: E402,F401  registers every tool
from app.config import AutomationMode, SecurityLevel, settings  # noqa: E402
from security.audit import audit  # noqa: E402
from security.permissions import permission_broker  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_state():
    """Reset shared singletons between tests."""
    audit.clear_memory()
    permission_broker.clear_session_grants()
    yield
    audit.clear_memory()
    permission_broker.clear_session_grants()


@pytest.fixture
def test_mode():
    previous = settings.automation_mode
    settings.automation_mode = AutomationMode.TEST
    yield
    settings.automation_mode = previous


@pytest.fixture
def production_mode():
    previous = settings.automation_mode
    settings.automation_mode = AutomationMode.PRODUCTION
    yield
    settings.automation_mode = previous


@pytest.fixture
def paranoid_mode():
    previous = settings.security_level
    settings.security_level = SecurityLevel.PARANOID
    yield
    settings.security_level = previous


@pytest.fixture
def sandbox() -> Path:
    path = settings.data_dir / "sandbox"
    path.mkdir(parents=True, exist_ok=True)
    return path
