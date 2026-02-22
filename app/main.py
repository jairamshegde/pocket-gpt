import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.modules.chat.presentation.routes import router as chat_router

app = FastAPI(title="Micro ChatGPT")

app.include_router(chat_router, prefix="/api")

# render the index.html file from static folder
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

