"""FastAPI and optional CLI entry points for Mihmansho V5."""
from __future__ import annotations

import argparse
import logging
import threading
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agents import BookingAgent
from config import API_HOST, API_PORT, APP_VERSION


logger = logging.getLogger("mihmansho.v5")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    complete: bool
    payload: dict[str, Any] | None
    state: dict[str, Any]
    intent: str | None
    faq_topic: str
    faq_answered: bool
    faq_sources: list[str]


class SessionStore:
    def __init__(self) -> None:
        self._agents: dict[str, BookingAgent] = {}
        self._lock = threading.RLock()

    def get_or_create(self, session_id: str | None) -> tuple[str, BookingAgent]:
        resolved_id = session_id or uuid.uuid4().hex
        with self._lock:
            agent = self._agents.get(resolved_id)
            if agent is None:
                agent = BookingAgent()
                self._agents[resolved_id] = agent
            return resolved_id, agent

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._agents.pop(session_id, None) is not None


app = FastAPI(title="Mihmansho Booking Assistant", version=APP_VERSION)
sessions = SessionStore()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": APP_VERSION}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        session_id, agent = sessions.get_or_create(request.session_id)
        reply = agent.ask(request.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Booking request failed for session %s", request.session_id)
        raise HTTPException(
            status_code=500,
            detail="خطا در پردازش درخواست.",
        ) from exc

    return ChatResponse(
        session_id=session_id,
        reply=reply,
        complete=agent.is_complete,
        payload=agent.get_payload(),
        state=agent.get_state(),
        intent=agent.get_intent(),
        faq_topic=agent.get_faq_topic(),
        faq_answered=agent.get_faq_answered(),
        faq_sources=agent.get_faq_sources(),
    )


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str) -> dict[str, bool]:
    return {"deleted": sessions.delete(session_id)}


def run_cli() -> None:
    agent = BookingAgent()
    print("دستیار رزرو V5 فعال شد.")
    print("برای خروج: exit | برای پاک کردن وضعیت: clear")

    while True:
        user_input = input("\nشما: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("برنامه بسته شد.")
            return
        if user_input.lower() == "clear":
            agent.clear_history()
            print("وضعیت رزرو پاک شد.")
            continue
        try:
            print("\nدستیار:")
            print(agent.ask(user_input))
        except Exception as exc:
            print(f"\nخطا: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the interactive terminal client instead of FastAPI.",
    )
    args = parser.parse_args()
    if args.cli:
        run_cli()
    else:
        import uvicorn

        if not API_HOST:
            parser.error("MIHMANSHO_HOST must be configured before starting the API.")
        uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=False)
