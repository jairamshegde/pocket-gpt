import os

from opentelemetry import trace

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
