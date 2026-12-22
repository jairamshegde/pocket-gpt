"""Stop must not mark the OpenAI and Anthropic SDK spans as errors. Uses the real instrumentors."""
import asyncio
import json

import pytest
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from app.core import observability
from app.modules.chat.infrastructure.llm_service import AnthropicLLMService, OpenAILLMService

OPENAI_CHUNK = {
    "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
    "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
}
ANTHROPIC_EVENTS = [
    {"type": "message_start", "message": {
        "id": "m1", "type": "message", "role": "assistant", "model": "m", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
]


def _sse(provider: str) -> bytes:
    if provider == "openai":
        return f"data: {json.dumps(OPENAI_CHUNK)}\n\n".encode()
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in ANTHROPIC_EVENTS
    ).encode()


def _service(provider: str, port: int):
    url = f"http://127.0.0.1:{port}"
    if provider == "openai":
        return OpenAILLMService("key", url, "m")
    from anthropic import AsyncAnthropic

    svc = AnthropicLLMService("key", "m")
    svc._client = AsyncAnthropic(api_key="key", base_url=url)
    return svc


@pytest.fixture
def sdk_spans(monkeypatch):
    """Run the real setup_tracing, with its spans kept in memory."""
    import phoenix.otel

    exporter = InMemorySpanExporter()
    real_register = phoenix.otel.register

    def register(**kwargs):
        provider = real_register(**kwargs, set_global_tracer_provider=False)
        provider.add_span_processor(SimpleSpanProcessor(exporter))  # instead of Phoenix
        return provider

    for instrumentor in (OpenAIInstrumentor(), AnthropicInstrumentor()):
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()
    monkeypatch.setattr(phoenix.otel, "register", register)
    monkeypatch.setattr(observability, "_tracing_ready", False)
    observability.setup_tracing()
    return exporter


async def _stream_one_chunk(provider: str, then_drop: bool):
    """Stream from a server that sends one chunk, then drops the connection or stalls.

    A stalled stream is cancelled, which is what Starlette does when the user presses Stop.
    """
    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        body = _sse(provider)
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"transfer-encoding: chunked\r\n\r\n" + f"{len(body):x}\r\n".encode() + body + b"\r\n"
        )
        await writer.drain()
        if not then_drop:
            await reader.read()  # until the client goes away
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    svc = _service(provider, server.sockets[0].getsockname()[1])
    got_chunk = asyncio.Event()

    async def consume():
        async for _ in svc.stream_chat([{"role": "user", "content": "hello"}]):
            got_chunk.set()

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(got_chunk.wait(), 5)
        if not then_drop:
            await asyncio.sleep(0.05)  # let the client wait for the next chunk
            task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 5)
    finally:
        server.close()


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_stop_does_not_mark_sdk_span_as_error(sdk_spans, provider):
    await _stream_one_chunk(provider, then_drop=False)
    spans = sdk_spans.get_finished_spans()
    assert spans
    assert [s.status.status_code for s in spans] == [StatusCode.UNSET] * len(spans)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_dropped_connection_still_marks_sdk_span_as_error(sdk_spans, provider):
    await _stream_one_chunk(provider, then_drop=True)
    assert StatusCode.ERROR in [s.status.status_code for s in sdk_spans.get_finished_spans()]
