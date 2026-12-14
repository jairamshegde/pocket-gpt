import json
import logging

from fastapi.testclient import TestClient

from app.core.observability import setup_logging, tracer
from app.modules.chat.application.chat_service import ChatService
from tests.test_chat_spans import FakeLLM, FakeRepo, default_settings  # noqa: F401  (autouse fixture)


def _lines(out: str) -> list[dict]:
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def test_log_line_has_trace_id(span_exporter, capsys):
    setup_logging()
    with tracer.start_as_current_span("probe") as span:
        logging.getLogger("t").info("x")
    (line,) = [l for l in _lines(capsys.readouterr().out) if l["message"] == "x"]
    assert line["trace_id"] == format(span.get_span_context().trace_id, "032x")
    assert line["span_id"] == format(span.get_span_context().span_id, "016x")


def test_log_line_outside_span_has_empty_ids(capsys):
    setup_logging()
    logging.getLogger("t").info("y")
    (line,) = [l for l in _lines(capsys.readouterr().out) if l["message"] == "y"]
    assert line["trace_id"] == ""


async def test_llm_call_log_has_no_content(span_exporter, capsys):
    setup_logging()
    svc = ChatService(FakeRepo(), FakeLLM())
    [_ async for _ in svc.stream_and_save("s1", "secret-text", "m1", {})]
    out = capsys.readouterr().out

    (line,) = [l for l in _lines(out) if l.get("event") == "llm_call"]
    assert line["session_id"] == "s1"
    assert line["provider"] == "fake"
    assert line["model"] == "m1"
    assert line["tokens_total"] == 3
    assert line["stopped"] is False
    assert "latency_ms" in line
    assert "secret-text" not in out


def test_http_request_logged(capsys):
    from app.main import app

    setup_logging()
    TestClient(app).get("/static/index.html")
    (line,) = [l for l in _lines(capsys.readouterr().out) if l.get("event") == "http_request"]
    assert line["method"] == "GET"
    assert line["path"] == "/static/index.html"
    assert line["status"] == 200
    assert "latency_ms" in line


def test_chat_stream_error_is_logged(capsys):
    from app.main import app
    from app.modules.chat.presentation.routes import get_llm_chat_service

    app.dependency_overrides[get_llm_chat_service] = lambda: ChatService(FakeRepo(), FakeLLM(fail=True))
    try:
        setup_logging()
        body = TestClient(app).post("/api/sessions/s1/chat", json={"content": "hi"}).text
    finally:
        app.dependency_overrides.clear()
    assert '"error": "llm down"' in body
    (line,) = [l for l in _lines(capsys.readouterr().out) if l.get("event") == "chat_error"]
    assert line["session_id"] == "s1"
    assert "RuntimeError: llm down" in line["exc_info"]
