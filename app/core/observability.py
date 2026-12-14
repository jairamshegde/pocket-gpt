import logging
import os
import sys

from opentelemetry import trace
from pythonjsonlogger.json import JsonFormatter

PROJECT_NAME = "pocket-gpt"
DEFAULT_COLLECTOR = "http://localhost:6006/v1/traces"

tracer = trace.get_tracer(PROJECT_NAME)
_tracing_ready = False


def setup_tracing() -> None:
    """Send spans to Phoenix and instrument the OpenAI and Anthropic SDKs. Safe to call twice.

    If Phoenix is not running, export fails in the background and the app keeps working.
    """
    global _tracing_ready
    if _tracing_ready:
        return
    from phoenix.otel import register

    register(
        project_name=PROJECT_NAME,
        endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", DEFAULT_COLLECTOR),
        batch=True,
        auto_instrument=True,
        verbose=False,
    )
    _tracing_ready = True


class _TraceIdFilter(logging.Filter):
    """Add the current trace and span ids to every record, so a log line leads to its Phoenix trace."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = trace.get_current_span().get_span_context()
        record.trace_id = format(ctx.trace_id, "032x") if ctx.is_valid else ""
        record.span_id = format(ctx.span_id, "016x") if ctx.is_valid else ""
        return True


def setup_logging(level: str = "INFO") -> None:
    """Send JSON log lines to stdout. Replaces any root handlers set earlier."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter("{asctime}{levelname}{name}{message}{trace_id}{span_id}", style="{")
    )
    handler.addFilter(_TraceIdFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
