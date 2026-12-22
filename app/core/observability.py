import logging
import os
import sys

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import Status, StatusCode
from pythonjsonlogger.json import JsonFormatter

PROJECT_NAME = "pocket-gpt"
DEFAULT_COLLECTOR = "http://localhost:6006/v1/traces"

tracer = trace.get_tracer(PROJECT_NAME)
_tracing_ready = False


class _StopIsNotAnError(SpanProcessor):
    """Clear the error status of cancelled spans.

    Stop cancels the request, and the OpenAI instrumentor reports that as a failed call.
    OpenTelemetry has no public way to clear an error status, so this uses the private fields.
    """

    def _on_ending(self, span) -> None:
        status = span.status
        if status.status_code is StatusCode.ERROR and (status.description or "").startswith(
            "CancelledError"
        ):
            span._status = Status()


def setup_tracing() -> None:
    """Send spans to Phoenix and instrument the OpenAI and Anthropic SDKs. Safe to call twice.

    If Phoenix is not running, export fails in the background and the app keeps working.
    """
    global _tracing_ready
    if _tracing_ready:
        return
    from phoenix.otel import register

    provider = register(
        project_name=PROJECT_NAME,
        endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", DEFAULT_COLLECTOR),
        batch=True,
        auto_instrument=True,
        verbose=False,
    )
    provider.add_span_processor(_StopIsNotAnError(), replace_default_processor=False)
    _tracing_ready = True


class _TraceIdFilter(logging.Filter):
    """Add the current trace and span ids to each record, so a log line leads to its trace."""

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
