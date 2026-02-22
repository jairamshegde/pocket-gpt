from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import json
import ollama

router = APIRouter()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    model: Optional[str] = "gemma3:270m-it-fp16"

@router.post("/chat")
async def chat(request: ChatRequest, raw_request: Request):
    try:
        async def stream_response():
            response = ollama.chat(
                model=request.model,
                messages=[m.model_dump() for m in request.messages],
                stream=True,
            )
            for chunk in response:
                if await raw_request.is_disconnected():
                    break
                yield json.dumps({"content": chunk['message']['content']}) + "\n"

        return StreamingResponse(stream_response(), media_type="application/x-ndjson")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
