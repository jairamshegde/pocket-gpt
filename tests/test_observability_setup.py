from app.core import observability


def test_setup_tracing_without_collector_does_not_raise(monkeypatch):
    monkeypatch.setenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:9/v1/traces")
    observability.setup_tracing()
    observability.setup_tracing()
    with observability.tracer.start_as_current_span("probe"):
        pass
