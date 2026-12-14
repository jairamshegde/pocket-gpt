import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from app.modules.chat.presentation.routes import router as chat_router
from app.modules.settings.routes import router as settings_router
from app.modules.chat.infrastructure.database import init_db
from app.modules.chat.domain.exceptions import ChatSessionNotFoundError
from app.modules.chat.infrastructure.llm_service import NoLLMProviderError
from app.core.observability import setup_logging, setup_tracing

logger = logging.getLogger("pocket_gpt.http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    setup_tracing()
    await init_db()
    yield


app = FastAPI(title="Pocket GPT", lifespan=lifespan)


@app.exception_handler(ChatSessionNotFoundError)
async def session_not_found(request: Request, exc: ChatSessionNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(NoLLMProviderError)
async def no_llm_provider(request: Request, exc: NoLLMProviderError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info(
        "request",
        extra={
            "event": "http_request",
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        },
    )
    return response

app.include_router(chat_router, prefix="/api")
app.include_router(settings_router, prefix="/api")

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
@app.get("/settings")
@app.get("/session/{session_id}")
def read_index(session_id: str = None):
    return FileResponse("static/index.html")
