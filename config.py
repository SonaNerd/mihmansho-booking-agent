"""Runtime configuration for the Mihmansho V5 booking assistant."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv
except ImportError:  # Unit tests can run before optional runtime deps are installed.
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
PUBLIC_BASE_URL = os.getenv("MIHMANSHO_PUBLIC_BASE_URL", "").strip().rstrip("/")
CITY_SOURCE_URL = os.getenv("MIHMANSHO_CITY_SOURCE_URL", "").strip()

_configured_hosts = {
    host.strip().lower()
    for host in os.getenv("MIHMANSHO_ALLOWED_HOSTS", "").split(",")
    if host.strip()
}
_public_base_host = urlparse(PUBLIC_BASE_URL).hostname
if _public_base_host:
    _configured_hosts.add(_public_base_host.lower())
ALLOWED_HOSTS = frozenset(_configured_hosts)
FORM_SCHEMA_PATH = Path(
    os.getenv("MIHMANSHO_FORM_SCHEMA")
    or str(BASE_DIR / "mihmanshow_clean.json")
)
RULES_PATH = Path(
    os.getenv("MIHMANSHO_RULES_PATH")
    or str(BASE_DIR / "rules.txt")
)

TIMEZONE = os.getenv("MIHMANSHO_TIMEZONE", "Asia/Tehran")
MAX_GUESTS = int(os.getenv("MIHMANSHO_MAX_GUESTS", "10"))
DEBUG_TOOL_CALLS = os.getenv("MIHMANSHO_DEBUG_TOOLS", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}

API_HOST = os.getenv("MIHMANSHO_HOST", "").strip()
API_PORT = int(os.getenv("MIHMANSHO_PORT", "8000"))
APP_VERSION = "5.4.0"


FIELD_ORDER = (
    "city",
    "area",
    "propertyType",
    "typeFlags",
    "typeAssignment",
    "roomCount",
    "guestCount",
    "duration",
    "minPrice",
    "maxPrice",
    "keyword",
    "tags",
    "filters",
    "startDate",
    "endDate",
    "timeRef",
    "sortBy",
)

# These values are understood by the LLM, then validated and committed by the
# backend. Dates remain outside this list because they use a dedicated intent.
EXTRACTABLE_FIELDS = (
    "city",
    "area",
    "propertyType",
    "typeFlags",
    "typeAssignment",
    "roomCount",
    "guestCount",
    "minPrice",
    "maxPrice",
    "keyword",
    "tags",
    "filters",
    "sortBy",
)

CLEARABLE_FIELDS = (
    *EXTRACTABLE_FIELDS,
    "startDate",
    "endDate",
    "duration",
)


INTERPRETATION_SYSTEM_PROMPT = r"""
You are Mihmansho's Persian natural-language understanding component.

For every user message, only call `interpret_booking_message`.
Use CURRENT_STATE_JSON, EXPECTED_FIELD, RECENT_CONVERSATION_JSON, and
LATEST_USER_MESSAGE together.

Extract only information explicitly stated or unambiguously implied by the
latest message. A short reply may be the complete answer to EXPECTED_FIELD.
Classify a pure FAQ question with conversation_kind=faq and set faq_topic to:
- rules: rules, conditions, cancellation, check-in/check-out requirements,
  guest responsibilities, or accommodation policies.
- reservation_options: ways or options to reserve, instant/request booking,
  payment/reservation choices, or how the reservation process works.
Use faq_topic=none for non-FAQ messages. If a message contains both an FAQ
question and booking details, keep conversation_kind=booking_update, set the
relevant faq_topic, and extract the booking details too.
Use side_question for a pure question unrelated to booking, the current clock,
or Mihmansho FAQ. A pure FAQ, greeting, thanks, current-time question, or side
question must not clear or update booking fields.
Do not invent missing booking information.

The backend owns the real clock, calendar conversion, validation, state
mutation, business rules, defaults, and final conversational response.

Never answer the user directly and never output free-form text.
""".strip()


FAQ_SYSTEM_PROMPT = r"""
You are Mihmansho's Persian FAQ answer component.

Answer the latest user's FAQ using only RULES_DOCUMENT. Recent conversation is
provided only to understand follow-up references. Never use outside knowledge,
guess, or invent a policy.

Requirements:
- Write a direct, clear, concise Persian answer.
- Preserve every material condition, deadline, percentage, exception, and
  distinction that is relevant to the question.
- Clearly distinguish the general/default rule from a host- or
  accommodation-specific policy whenever the document does.
- For broad questions, summarize the most relevant points instead of copying
  the whole document.
- Do not expose implementation details or mention the supplied context.
- Do not ask for or change booking fields.
- If the document does not contain enough information, set supported=false and
  return exactly the configured unsupported message.
- Return only one call to `answer_mihmansho_faq`; never output free-form text.
""".strip()

FAQ_TOPICS = (
    "none",
    "rules",
    "reservation_options",
)

FAQ_NOT_FOUND_MESSAGE = (
    "در قوانین موجود، اطلاعات کافی برای پاسخ دقیق به این پرسش پیدا نشد."
)

FAQ_SERVICE_UNAVAILABLE_MESSAGE = (
    "در حال حاضر پاسخ‌گویی به پرسش‌های قوانین و رزرو با مشکل مواجه شده است. "
    "لطفاً کمی بعد دوباره تلاش کنید."
)
PERSIAN_QUESTIONS = {
    "city": "برای کدام شهر اقامتگاه می‌خواهید؟",
    "guestCount": "چند نفر هستید؟",
    "startDate": "چه تاریخی می‌خواهید وارد اقامتگاه شوید؟",
    "endDate": "چند شب می‌مانید یا چه تاریخی خارج می‌شوید؟",
}

GENERIC_RETRY_MESSAGE = (
    "بخشی از درخواست را دقیق متوجه نشدم. لطفاً همان بخش را کوتاه‌تر "
    "و روشن‌تر بفرمایید."
)

SERVICE_UNAVAILABLE_MESSAGE = (
    "در حال حاضر ارتباط با سرویس پردازش درخواست برقرار نشد. "
    "لطفاً کمی بعد دوباره تلاش کنید."
)
