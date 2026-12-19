"""
title: Mihmansho Booking Agent V5.4 FAQ
author: Mihmansho
version: 5.4.0
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        API_URL: str = Field(
            default="",
            description="Mihmansho V5 POST /chat endpoint.",
        )
        TIMEOUT_SECONDS: int = Field(
            default=90,
            description="Backend request timeout.",
        )
        BYPASS_PROXY: bool = Field(
            default=True,
            description="Ignore HTTP_PROXY for the Mihmansho API.",
        )

    def __init__(self):
        self.valves = self.Valves()

    @staticmethod
    def _last_user_message(body: dict[str, Any]) -> str:
        for message in reversed(body.get("messages", [])):
            if message.get("role") != "user":
                continue

            content = message.get("content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                return "\n".join(parts).strip()
        return ""

    def _send_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        api_url = self.valves.API_URL.strip()
        if not api_url:
            raise ValueError("The backend endpoint is not configured.")
        parsed_url = urlparse(api_url)
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.hostname
            or parsed_url.username
            or parsed_url.password
        ):
            raise ValueError("The backend endpoint must be an HTTP(S) URL without credentials.")

        request = urllib.request.Request(
            api_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        if self.valves.BYPASS_PROXY:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            response_context = opener.open(
                request,
                timeout=self.valves.TIMEOUT_SECONDS,
            )
        else:
            response_context = urllib.request.urlopen(  # nosec B310
                request,
                timeout=self.valves.TIMEOUT_SECONDS,
            )

        with response_context as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("Backend response must be a JSON object.")
        return result

    async def pipe(
        self,
        body: dict[str, Any],
        __metadata__: dict[str, Any] | None = None,
        __user__: dict[str, Any] | None = None,
        __chat_id__: str | None = None,
        __session_id__: str | None = None,
        __task__: str | None = None,
    ):
        # Do not send Open WebUI title/tag generation tasks to the booking agent.
        if __task__:
            return "رزرو اقامتگاه"

        metadata = __metadata__ or {}
        user_message = metadata.get("user_prompt") or self._last_user_message(body)
        if not isinstance(user_message, str) or not user_message.strip():
            return "پیام کاربر دریافت نشد."

        chat_id = (
            __chat_id__
            or metadata.get("chat_id")
            or body.get("chat_id")
            or body.get("id")
            or __session_id__
            or metadata.get("session_id")
        )
        if not chat_id:
            return "شناسهٔ گفتگو در دسترس نیست. لطفاً یک گفتگوی جدید باز کنید."

        user_id = (__user__ or {}).get("id", "anonymous")
        booking_session_id = f"openwebui:{user_id}:{chat_id}"
        payload = {
            "message": user_message.strip(),
            "session_id": booking_session_id,
        }

        try:
            result = await asyncio.to_thread(self._send_request, payload)
            reply = result.get("reply")
            if isinstance(reply, str) and reply.strip():
                return reply
            return "پاسخی از Agent رزرو دریافت نشد."
        except urllib.error.HTTPError as exc:
            return f"Backend رزرو خطای HTTP {exc.code} برگرداند."
        except urllib.error.URLError:
            return "ارتباط Open WebUI با Backend رزرو برقرار نشد."
        except Exception:
            return "هنگام اجرای Agent رزرو خطایی رخ داد."
