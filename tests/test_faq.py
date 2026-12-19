from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from agents import BookingAgent, OpenAIFAQResponder, RulesKnowledgeBase
from config import FAQ_NOT_FOUND_MESSAGE, FAQ_SERVICE_UNAVAILABLE_MESSAGE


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


def interpretation(**updates):
    result = {
        "conversation_kind": "booking_update",
        "faq_topic": "none",
        "current_datetime_request": "none",
        "clear_fields": [],
        "clarification_needed": False,
        "clarification_question": None,
        "date_intent": None,
    }
    result.update({name: None for name in EXTRACTABLE_FIELDS})
    result.update(updates)
    return result


class FakeInterpreter:
    def __init__(self, replies):
        self.replies = replies

    def interpret(self, user_message, current_state, recent_history, expected_field):
        return self.replies[user_message]


class FakeFAQResponder:
    def __init__(self, result=None, error=None):
        self.result = result or {
            "supported": True,
            "answer": "پاسخ مستند FAQ",
            "source_sections": ["قوانین کنسلی رزرو محل اقامت"],
        }
        self.error = error
        self.calls = []

    def answer(self, user_message, faq_topic, recent_history):
        self.calls.append((user_message, faq_topic, recent_history))
        if self.error:
            raise self.error
        return self.result


class FakeTools:
    def validate_guest_count(self, count):
        return {"valid": 1 <= count <= 10, "message_fa": "تعداد نامعتبر است."}


class FakeOpenAIClient:
    def __init__(self, arguments):
        self.arguments = arguments
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    def create(self, **kwargs):
        self.calls.append(kwargs)
        function = SimpleNamespace(
            name="answer_mihmansho_faq",
            arguments=json.dumps(self.arguments, ensure_ascii=False),
        )
        message = SimpleNamespace(
            tool_calls=[SimpleNamespace(function=function)]
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )


def make_agent(replies, faq_responder):
    return BookingAgent(
        interpreter=FakeInterpreter(replies),
        faq_responder=faq_responder,
        tools=FakeTools(),
        schema_path=PROJECT_DIR / "mihmanshow_clean.json",
        rules_path=PROJECT_DIR / "rules.txt",
    )


def test_rules_document_loads_expected_sections():
    knowledge = RulesKnowledgeBase(PROJECT_DIR / "rules.txt")

    assert "قوانین کنسلی رزرو محل اقامت" in knowledge.section_titles
    assert "قوانین رزرو و تحویل محل اقامت (ملک)" in knowledge.section_titles
    assert "قوانین میهمانان" in knowledge.section_titles
    assert "بیش از۷۲ ساعت" in knowledge.text


def test_openai_faq_responder_sends_rules_and_parses_grounded_answer():
    client = FakeOpenAIClient(
        {
            "supported": True,
            "answer": "بیش از ۷۲ ساعت مانده، ۲۰٪ کل مبلغ کسر می‌شود.",
            "source_sections": ["قوانین کنسلی رزرو محل اقامت"],
        }
    )
    responder = OpenAIFAQResponder(
        client=client,
        rules_path=PROJECT_DIR / "rules.txt",
    )

    result = responder.answer(
        "اگر چهار روز قبل کنسل کنم چقدر کسر می‌شود؟",
        "rules",
        [],
    )

    assert result["supported"] is True
    assert result["source_sections"] == ["قوانین کنسلی رزرو محل اقامت"]
    sent_context = client.calls[0]["messages"][1]["content"]
    assert "RULES_DOCUMENT" in sent_context
    assert "بیش از۷۲ ساعت" in sent_context


def test_pure_rules_faq_preserves_existing_booking_state():
    booking_message = "چالوس دو نفریم"
    faq_message = "اگر رزرو را کنسل کنم چقدر کم می‌شود؟"
    responder = FakeFAQResponder()
    agent = make_agent(
        {
            booking_message: interpretation(city=["چالوس"], guestCount=2),
            faq_message: interpretation(
                conversation_kind="faq",
                faq_topic="rules",
                # Even a bad model output cannot mutate state on a pure FAQ.
                city=["کیش"],
                guestCount=9,
                clear_fields=["city"],
            ),
        },
        responder,
    )

    agent.ask(booking_message)
    before = agent.get_state()
    reply = agent.ask(faq_message)

    assert reply.startswith("پاسخ مستند FAQ")
    assert "چه تاریخی" in reply
    assert agent.get_state() == before
    assert agent.get_intent() == "faq"
    assert agent.get_faq_topic() == "rules"
    assert agent.get_faq_answered() is True
    assert agent.get_faq_sources() == ["قوانین کنسلی رزرو محل اقامت"]
    assert responder.calls[0][1] == "rules"


def test_reservation_options_faq_is_answered_without_state_change():
    message = "چه روش‌هایی برای پرداخت و رزرو دارم؟"
    responder = FakeFAQResponder(
        {
            "supported": True,
            "answer": "روش‌های رزرو طبق قوانین توضیح داده شد.",
            "source_sections": ["قوانین رزرو و تحویل محل اقامت (ملک)"],
        }
    )
    agent = make_agent(
        {
            message: interpretation(
                conversation_kind="faq",
                faq_topic="reservation_options",
            )
        },
        responder,
    )

    reply = agent.ask(message)

    assert "روش‌های رزرو" in reply
    assert "برای کدام شهر" in reply
    assert agent.get_state().get("city") is None
    assert agent.get_faq_topic() == "reservation_options"


def test_mixed_faq_and_booking_message_keeps_both_behaviors():
    message = "قوانین کنسلی چیه؟ برای چالوس دو نفریم"
    responder = FakeFAQResponder()
    agent = make_agent(
        {
            message: interpretation(
                conversation_kind="booking_update",
                faq_topic="rules",
                city=["چالوس"],
                guestCount=2,
            )
        },
        responder,
    )

    reply = agent.ask(message)

    assert reply.startswith("پاسخ مستند FAQ")
    assert "چه تاریخی" in reply
    assert agent.get_state()["city"] == ["چالوس"]
    assert agent.get_state()["guestCount"] == 2
    assert agent.get_intent() == "booking_update"
    assert agent.get_faq_topic() == "rules"


def test_pure_faq_after_complete_booking_does_not_run_search():
    message = "ساعت ورود و خروج چنده؟"
    responder = FakeFAQResponder(
        {
            "supported": True,
            "answer": "تحویل پیش‌فرض ساعت ۱۴ و تخلیه ساعت ۱۲ است.",
            "source_sections": ["قوانین رزرو و تحویل محل اقامت (ملک)"],
        }
    )
    agent = make_agent(
        {
            message: interpretation(
                conversation_kind="faq",
                faq_topic="rules",
            )
        },
        responder,
    )
    agent.state.values.update(
        {
            "city": ["چالوس"],
            "guestCount": 2,
            "startDate": "2026-08-15",
            "endDate": "2026-08-17",
            "duration": 2,
        }
    )
    agent.state.start_date_jalali = "1405-05-24"
    agent.state.end_date_jalali = "1405-05-26"
    agent.state.dates_validated = True

    reply = agent.ask(message)

    assert reply == "تحویل پیش‌فرض ساعت ۱۴ و تخلیه ساعت ۱۲ است."
    assert "اطلاعات نهایی رزرو" not in reply


def test_unsupported_faq_uses_fixed_grounding_message():
    message = "آیا بیمه مسافرتی رایگان می‌دهید؟"
    responder = FakeFAQResponder(
        {
            "supported": False,
            "answer": FAQ_NOT_FOUND_MESSAGE,
            "source_sections": [],
        }
    )
    agent = make_agent(
        {
            message: interpretation(
                conversation_kind="faq",
                faq_topic="reservation_options",
            )
        },
        responder,
    )

    reply = agent.ask(message)

    assert FAQ_NOT_FOUND_MESSAGE in reply
    assert agent.get_faq_answered() is False
    assert agent.get_faq_sources() == []


def test_faq_service_failure_does_not_break_booking_flow():
    message = "قوانین ورود چیه؟"
    responder = FakeFAQResponder(error=RuntimeError("service down"))
    agent = make_agent(
        {
            message: interpretation(
                conversation_kind="faq",
                faq_topic="rules",
            )
        },
        responder,
    )

    reply = agent.ask(message)

    assert FAQ_SERVICE_UNAVAILABLE_MESSAGE in reply
    assert "برای کدام شهر" in reply
    assert agent.get_faq_answered() is False


def test_clear_history_resets_faq_metadata():
    message = "قوانین کنسلی چیه؟"
    agent = make_agent(
        {
            message: interpretation(
                conversation_kind="faq",
                faq_topic="rules",
            )
        },
        FakeFAQResponder(),
    )
    agent.ask(message)

    agent.clear_history()

    assert agent.get_intent() is None
    assert agent.get_faq_topic() == "none"
    assert agent.get_faq_answered() is False
    assert agent.get_faq_sources() == []
