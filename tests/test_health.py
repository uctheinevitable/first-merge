import psycopg
import pytest
from fastapi import Request

from backend import main


@pytest.mark.parametrize("available", [True, False])
def test_health(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    def probe() -> str:
        if not available:
            raise psycopg.OperationalError("private connection details")
        return "PostgreSQL"

    monkeypatch.setattr(main, "server_version", probe)
    response = main.health(Request({
        "type": "http", "method": "GET", "path": "/health",
        "headers": [], "query_string": b"",
    }))
    assert response.status_code == (200 if available else 503)
    expected = b"PostgreSQL connected" if available else b"PostgreSQL unavailable"
    assert expected in response.body
    assert b"private connection details" not in response.body
