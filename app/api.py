"""Stage 7: serve search and answers over HTTP, protected by an API key."""
import os
import secrets
from contextlib import asynccontextmanager

import requests
import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from rag import ask
from retrieve import Retriever

state = {}
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_key(key: str = Depends(key_header)):
    expected = os.getenv("API_KEY")
    if not expected or not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong API key")


@asynccontextmanager
async def lifespan(app):
    state["retriever"] = Retriever()
    yield
    state["retriever"].close()


app = FastAPI(title="Handbook Assistant", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search", dependencies=[Depends(check_key)])
def search(body: Question):
    results = state["retriever"].search(body.question)
    return [{k: r[k] for k in ("page", "topic", "section", "text")} for r in results]


@app.post("/ask", dependencies=[Depends(check_key)])
def ask_question(body: Question):
    try:
        answer, pages = ask(state["retriever"], body.question)
    except requests.RequestException:
        raise HTTPException(502, "The LLM is not reachable. Is Ollama running?")
    return {"answer": answer, "pages_searched": pages}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)