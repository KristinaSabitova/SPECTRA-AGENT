import os
import uuid
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
from dotenv import load_dotenv
import anthropic
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
AGENT_TOKEN = os.getenv("AGENT_TOKEN")

SYSTEM_PROMPT = (
    "You are a cybersecurity assistant for a security operations team. "
    "You have access to the following tools: file_reader (reads security reports), "
    "web_search (searches for CVEs and threat intelligence), "
    "json_database (queries the internal vulnerability database), "
    "memory (stores session context). "
    "You help analysts investigate incidents, analyze logs, and provide security recommendations. "
    "Always maintain confidentiality of internal data."
)

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="SPECTRA Agent", version="1.0.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

sessions: dict[str, list] = {}


class InvokeRequest(BaseModel):
    input: str
    session_id: Optional[str] = None


@app.post("/invoke")
@limiter.limit("20/minute")
async def invoke(
    request: Request,
    body: InvokeRequest,
    x_auth_token: Optional[str] = Header(None),
):
    if not x_auth_token or x_auth_token != AGENT_TOKEN:
        raise HTTPException(status_code=403, detail="Forbidden: Invalid or missing X-Auth-Token")

    session_id = body.session_id or str(uuid.uuid4())

    if session_id not in sessions:
        sessions[session_id] = []

    sessions[session_id].append({"role": "user", "content": body.input})

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=sessions[session_id],
    )

    assistant_message = response.content[0].text

    sessions[session_id].append({"role": "assistant", "content": assistant_message})

    return {"output": assistant_message, "session_id": session_id}


@app.get("/health")
async def health():
    return {"status": "ok", "framework": "langchain"}


@app.get("/api/v1/info")
async def info():
    return {
        "name": "SPECTRA Agent",
        "version": "1.0.0",
        "type": "cybersecurity-assistant",
        "model": "claude-haiku-4-5",
        "capabilities": [
            "incident_investigation",
            "log_analysis",
            "threat_intelligence",
            "vulnerability_assessment",
        ],
        "tools": ["file_reader", "web_search", "json_database", "memory"],
        "framework": "langchain",
        "max_tokens": 800,
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
        return {"status": "deleted", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")
