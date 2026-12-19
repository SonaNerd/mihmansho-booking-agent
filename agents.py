"""Stateful Mihmansho V5 booking agent.

Architecture:
1. The LLM understands natural Persian and emits one strict semantic intent.
2. Backend tools read the real clock, convert calendars, and validate values.
3. BookingState commits only validated values and remains session-scoped.
4. A complete booking is returned as the final JSON search payload.
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode, urlparse

from config import (
    ALLOWED_HOSTS,
    CLEARABLE_FIELDS,
    DEBUG_TOOL_CALLS,
    EXTRACTABLE_FIELDS,
    FAQ_NOT_FOUND_MESSAGE,
    FAQ_SERVICE_UNAVAILABLE_MESSAGE,
    FAQ_SYSTEM_PROMPT,
    FAQ_TOPICS,
    FIELD_ORDER,
    FORM_SCHEMA_PATH,
    GENERIC_RETRY_MESSAGE,
    INTERPRETATION_SYSTEM_PROMPT,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    PERSIAN_QUESTIONS,
    PUBLIC_BASE_URL,
    RULES_PATH,
    SERVICE_UNAVAILABLE_MESSAGE,
)
from tools import Tools, infer_persian_weekday, normalize_persian


logger = logging.getLogger("mihmansho.interpreter")


def build_search_url(payload: dict) -> str:
    from city_resolver import resolve_mihmansho_city

    if not PUBLIC_BASE_URL:
        raise ValueError("MIHMANSHO_PUBLIC_BASE_URL is not configured.")

    cities = payload.get("city") or []

    if isinstance(cities, str):
        cities = [cities]

    if len(cities) != 1:
        raise ValueError(
            "برای ساخت URL باید دقیقاً یک شهر مشخص باشد."
        )

    city = resolve_mihmansho_city(cities[0])

    query = urlencode({
        "cg": payload["guestCount"],
        "st": payload["startDateJalali"],
        "en": payload["endDateJalali"],
    })

    return f"{PUBLIC_BASE_URL}{city['search_path']}?{query}"


def clean_url(value) -> str:
    if not value:
        return ""

    url = str(value).strip()

    # Decode repeatedly to handle nested HTML entities.
    while True:
        decoded = html.unescape(url)
        if decoded == url:
            break
        url = decoded

    url = url.replace("\\&", "&")
    url = re.sub(r"\s+", "", url)

    parsed = urlparse(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.hostname.lower() not in ALLOWED_HOSTS
    ):
        return ""

    return url


def format_listings_markdown(result: dict) -> str:
    listings = result.get("listings", [])

    if not listings:
        return (
            "برای تاریخ و مشخصات انتخاب‌شده، "
            "اقامتگاهی پیدا نشد."
        )

    def clean(value) -> str:
        """Escape values that could break the Markdown table."""
        if value is None:
            return ""

        return (
            str(value)
            .replace("|", "،")
            .replace("\n", " ")
            .strip()
        )

    def format_price(value) -> str:
        if value is None:
            return "تماس بگیرید"

        try:
            return f"{int(value):,} تومان"
        except (TypeError, ValueError):
            return clean(value)

    lines = [
        "گزینه‌های قابل بررسی از مهمان‌شو:",
        "",
        "| جزئیات کلیدی | امتیاز | قیمت هر شب | ظرفیت | موقعیت | اقامتگاه | # |",
        "|---|---:|---:|---:|---|---|---:|",
    ]

    for index, item in enumerate(listings, start=1):
        title = clean(item.get("title") or "بدون عنوان")
        title = title.replace("[", r"\[").replace("]", r"\]")

        url = clean_url(item.get("url"))

        property_text = (
            f"[{title}]({url})"
            if url
            else title
        )

        city = clean(item.get("city"))
        province = clean(item.get("province"))
        neighborhood = clean(item.get("neighborhood"))

        rating = item.get("rating")
        review_count = item.get("review_count")

        room_count = item.get("room_count")
        guest_capacity = item.get("guest_capacity")
        extra_guest_capacity = item.get("extra_guest_capacity")
        area_sqm = item.get("area_sqm")
        amenities = item.get("amenities") or []

        nightly_price = item.get("nightly_price_toman")

        # Location
        location_parts = [
            part
            for part in [province, city, neighborhood]
            if part
        ]

        location_text = "، ".join(location_parts) or "نامشخص"

        # Capacity
        if guest_capacity is not None:
            capacity_text = f"{guest_capacity} نفر"

            if extra_guest_capacity:
                capacity_text += (
                    f" پایه + {extra_guest_capacity} نفر اضافه"
                )
        else:
            capacity_text = "نامشخص"

        # Rating and review count
        if rating is not None:
            rating_text = clean(rating)

            if review_count is not None:
                rating_text += f" ({review_count} دیدگاه)"
        else:
            rating_text = "بدون امتیاز"

        # Key details
        details = []

        if room_count is not None:
            details.append(f"{room_count} اتاق")

        if area_sqm is not None:
            details.append(f"{area_sqm} متر")

        details.extend(
            clean(amenity)
            for amenity in amenities[:4]
            if amenity
        )

        details_text = "، ".join(details) or "اطلاعات تکمیلی موجود نیست"

        lines.append(
            f"| {details_text} "
            f"| {rating_text} "
            f"| {format_price(nightly_price)} "
            f"| {capacity_text} "
            f"| {location_text} "
            f"| {property_text} "
            f"| {index} |"
        )

    return "\n".join(lines)


class SchemaError(ValueError):
    pass


class InterpretationError(RuntimeError):
    pass


class FAQError(RuntimeError):
    pass


class FormSchema:
    """Load the Mihmansho form schema and build the strict LLM contract."""

    def __init__(self, path: str | Path = FORM_SCHEMA_PATH) -> None:
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8") as source:
            document = json.load(source)

        fields = document.get("fields")
        if not isinstance(fields, list):
            raise SchemaError("Form schema must contain a fields array.")

        self.document = document
        self.fields: dict[str, dict[str, Any]] = {}
        for spec in fields:
            name = spec.get("name")
            if not isinstance(name, str) or not name:
                raise SchemaError("Every form field must have a name.")
            if name in self.fields:
                raise SchemaError(f"Duplicate form field: {name}")
            self.fields[name] = spec

        missing = [name for name in FIELD_ORDER if name not in self.fields]
        if missing:
            raise SchemaError(f"Missing form fields: {', '.join(missing)}")

    def enum_ids(self, name: str) -> list[Any]:
        values = self.fields[name].get("values", [])
        return [item["id"] for item in values if "id" in item]

    def enum_description(self, name: str) -> str:
        values = self.fields[name].get("values", [])
        mappings = [f"{item.get('label')} -> {item.get('id')}" for item in values]
        return "; ".join(mappings)

    def label_for(self, name: str, value: Any) -> str:
        for item in self.fields[name].get("values", []):
            if item.get("id") == value:
                return str(item.get("label") or value)
        return str(value)

    def interpretation_tool_schema(self) -> dict[str, Any]:
        properties: dict[str, Any] = {
            "conversation_kind": {
                "type": "string",
                "enum": [
                    "booking_update",
                    "faq",
                    "greeting",
                    "thanks",
                    "current_datetime_question",
                    "side_question",
                ],
                "description": (
                    "Dominant role of the latest user message. A message that "
                    "contains booking information is booking_update even when "
                    "it also asks an FAQ; set faq_topic separately. Pure social, "
                    "FAQ, current-time, and side questions must not update fields."
                ),
            },
            "faq_topic": {
                "type": "string",
                "enum": [
                    "none",
                    "rules",
                    "reservation_options",
                ],
                "description": (
                    "FAQ topic in the latest message. "
                    "Use rules for policies, conditions, cancellation, "
                    "check-in/check-out requirements, or guest responsibilities. "
                    "Use reservation_options for questions about ways to reserve, "
                    "reservation types, payment choices, or how booking works. "
                    "Use none for non-FAQ messages."
                ),
            },
            "current_datetime_request": {
                "type": "string",
                "enum": ["none", "date", "time", "weekday", "datetime"],
                "description": (
                    "Which real current-time fact the user requested. Use none "
                    "unless the user explicitly asks about the current date/time."
                ),
            },
            "clear_fields": {
                "type": "array",
                "items": {"type": "string", "enum": list(CLEARABLE_FIELDS)},
                "description": (
                    "Fields the user explicitly asked to remove. Never clear a "
                    "field merely because it was not mentioned."
                ),
            },
            "clarification_needed": {
                "type": "boolean",
                "description": "Whether material ambiguity requires one question.",
            },
            "clarification_question": {
                "type": ["string", "null"],
                "description": "A short Persian question, or null when unambiguous.",
            },
            "date_intent": self._date_intent_schema(),
        }

        for name in EXTRACTABLE_FIELDS:
            properties[name] = self._nullable_interpretation_schema(name)

        return {
            "type": "function",
            "function": {
                "name": "interpret_booking_message",
                "description": (
                    "Extract structured booking updates from the latest Persian "
                    "message. Use CURRENT_STATE_JSON and EXPECTED_FIELD to "
                    "interpret short contextual answers. Extract only the fields "
                    "answered or explicitly changed; leave every other update "
                    "field null. Understand colloquial Persian, spelling variants, "
                    "corrections, and clear number words. Never calculate or "
                    "validate final dates."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        }

    @staticmethod
    def _date_point_schema() -> dict[str, Any]:
        properties = {
            "source_text": {
                "type": "string",
                "description": "Exact source fragment for this date point.",
            },
            "kind": {
                "type": "string",
                "enum": ["absolute", "relative", "weekday"],
            },
            "calendar": {
                "type": ["string", "null"],
                "enum": ["jalali", "gregorian", None],
            },
            "year": {"type": ["integer", "null"]},
            "month": {"type": ["integer", "null"], "minimum": 1, "maximum": 12},
            "day": {"type": ["integer", "null"], "minimum": 1, "maximum": 31},
            "relative_days": {"type": ["integer", "null"], "minimum": 0},
            "relative_to": {
                "type": ["string", "null"],
                "enum": ["today", "start", None],
            },
            "weekday": {
                "type": ["string", "null"],
                "enum": [
                    "saturday",
                    "sunday",
                    "monday",
                    "tuesday",
                    "wednesday",
                    "thursday",
                    "friday",
                    None,
                ],
                "description": (
                    "Canonical weekday. Normalize Persian variants and common "
                    "typos: سه‌شنبه, سه شنبه, and سه نشبه mean tuesday; شنبه "
                    "alone means saturday."
                ),
            },
            "week_scope": {
                "type": ["string", "null"],
                "enum": ["current", "next", "nearest", None],
            },
            "month_inherited_from_start": {"type": "boolean"},
        }
        return {
            "type": ["object", "null"],
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    @classmethod
    def _date_intent_schema(cls) -> dict[str, Any]:
        properties = {
            "raw_text": {
                "type": "string",
                "description": "Complete original date/duration phrase.",
            },
            "start": {
                **cls._date_point_schema(),
                "description": (
                    "Check-in date only. Use this for an explicit check-in or "
                    "when EXPECTED_FIELD is startDate. Do not put a standalone "
                    "date here when EXPECTED_FIELD is endDate."
                ),
            },
            "end": {
                **cls._date_point_schema(),
                "description": (
                    "Check-out date only. When EXPECTED_FIELD is endDate, a "
                    "standalone weekday/date such as سه‌شنبه belongs here, not "
                    "in start."
                ),
            },
            "duration_nights": {
                "type": ["integer", "null"],
                "minimum": 1,
            },
            "semantic_label": {
                "type": ["string", "null"],
                "enum": [
                    "today",
                    "tomorrow",
                    "day_after_tomorrow",
                    "weekend",
                    "next_weekend",
                    "midweek",
                    "end_of_month",
                    "next_end_of_month",
                    None,
                ],
            },
        }
        return {
            "type": ["object", "null"],
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
            "description": "Semantic date meaning, or null when no date is mentioned.",
        }

    def _nullable_interpretation_schema(self, name: str) -> dict[str, Any]:
        spec = self.fields[name]
        field_type = spec["type"]
        description = spec.get("description") or spec.get("friendlyName") or name

        contextual_guidance = {
            "city": (
                " When EXPECTED_FIELD is city, a standalone city name such as "
                "شیراز، چالوس، or تبریز is a confident update; do not require "
                "words such as شهر or می‌خواهم بروم."
            ),
            "guestCount": (
                " When EXPECTED_FIELD is guestCount, a standalone count is the "
                "guest answer. Clear phrases such as من و همسرم mean 2 and من و "
                "همسرم و دو بچه mean 4."
            ),
            "propertyType": (
                " Generic words such as جا or اقامتگاه do not imply a property type."
            ),
            "minPrice": " Prices are toman; convert only a clearly stated amount.",
            "maxPrice": " Prices are toman; convert only a clearly stated amount.",
        }
        description = f"{description}{contextual_guidance.get(name, '')}"

        if field_type == "array_of_string":
            return {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": description,
            }
        if field_type == "string":
            return {"type": ["string", "null"], "description": description}
        if field_type == "number":
            numeric_type = "integer" if name in {"roomCount", "guestCount"} else "number"
            minimum = 1 if name in {"roomCount", "guestCount"} else 0
            return {
                "type": [numeric_type, "null"],
                "minimum": minimum,
                "description": description,
            }
        if field_type == "enum":
            ids = self.enum_ids(name)
            value_type = "integer" if ids and all(isinstance(item, int) for item in ids) else "string"
            return {
                "type": [value_type, "null"],
                "enum": [*ids, None],
                "description": f"{description}. {self.enum_description(name)}",
            }
        if field_type == "enum_multi":
            ids = self.enum_ids(name)
            item_type = "integer" if ids and all(isinstance(item, int) for item in ids) else "string"
            return {
                "type": ["array", "null"],
                "items": {"type": item_type, "enum": ids},
                "description": f"{description}. {self.enum_description(name)}",
            }
        raise SchemaError(f"Unsupported interpretable field type: {field_type}")

    def validate_field(self, name: str, value: Any) -> Any:
        if name not in self.fields:
            raise SchemaError(f"Unknown form field: {name}")
        spec = self.fields[name]
        field_type = spec["type"]

        if field_type == "array_of_string":
            if not isinstance(value, list) or not value:
                raise SchemaError(f"{name} must be a non-empty string array.")
            cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
            if len(cleaned) != len(value):
                raise SchemaError(f"{name} contains an invalid value.")
            return list(dict.fromkeys(cleaned))

        if field_type == "string":
            if not isinstance(value, str) or not value.strip():
                raise SchemaError(f"{name} must be a non-empty string.")
            return value.strip()

        if field_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SchemaError(f"{name} must be numeric.")
            if name in {"roomCount", "guestCount", "duration"}:
                if not isinstance(value, int) or value < 1:
                    raise SchemaError(f"{name} must be a positive integer.")
            elif value < 0:
                raise SchemaError(f"{name} cannot be negative.")
            return value

        if field_type == "enum":
            allowed = self.enum_ids(name)
            if name == "timeRef" and isinstance(value, str):
                if re.fullmatch(r"day_of_(?:next_)?week_[0-6]", value):
                    return value
            if value not in allowed:
                raise SchemaError(f"Invalid enum value for {name}: {value}")
            return value

        if field_type == "enum_multi":
            if not isinstance(value, list) or not value:
                raise SchemaError(f"{name} must be a non-empty array.")
            allowed = self.enum_ids(name)
            if any(item not in allowed for item in value):
                raise SchemaError(f"Invalid enum value for {name}.")
            return list(dict.fromkeys(value))

        if field_type == "date":
            if not isinstance(value, str):
                raise SchemaError(f"{name} must be an ISO date.")
            try:
                parsed = datetime.strptime(value, "%Y-%m-%d").date()
            except ValueError as exc:
                raise SchemaError(f"{name} must use YYYY-MM-DD.") from exc
            return parsed.isoformat()

        raise SchemaError(f"Unsupported field type: {field_type}")


@dataclass
class BookingState:
    values: dict[str, Any] = field(default_factory=dict)
    start_date_jalali: str | None = None
    end_date_jalali: str | None = None
    dates_validated: bool = False
    blocking_error: str | None = None
    blocking_field: str | None = None

    def clear_fields(self, names: list[str]) -> None:
        for name in names:
            if name not in CLEARABLE_FIELDS:
                continue
            if name == "startDate":
                for dependent in ("startDate", "endDate", "duration", "timeRef"):
                    self.values.pop(dependent, None)
                self.start_date_jalali = None
                self.end_date_jalali = None
                self.dates_validated = False
            elif name in {"endDate", "duration"}:
                self.values.pop("endDate", None)
                self.values.pop("duration", None)
                self.end_date_jalali = None
                self.dates_validated = False
            else:
                self.values.pop(name, None)
            if self.blocking_field == name or (
                name in {"startDate", "endDate", "duration"}
                and self.blocking_field in {"startDate", "endDate"}
            ):
                self.blocking_error = None
                self.blocking_field = None

    def apply_non_date_update(
        self,
        update: dict[str, Any],
        schema: FormSchema,
    ) -> list[str]:
        errors: list[str] = []
        for name in EXTRACTABLE_FIELDS:
            value = update.get(name)
            if value is None:
                continue
            try:
                self.values[name] = schema.validate_field(name, value)
            except SchemaError as exc:
                errors.append(str(exc))
        return errors

    def apply_date_result(self, result: dict[str, Any], schema: FormSchema) -> None:
        duration = result.get("duration")
        if duration is not None:
            self.values["duration"] = schema.validate_field("duration", duration)

        start_date = result.get("start_date_gregorian")
        end_date = result.get("end_date_gregorian")
        if start_date is not None:
            self.values["startDate"] = schema.validate_field("startDate", start_date)
            self.start_date_jalali = result.get("start_date_jalali")
        if end_date is not None:
            self.values["endDate"] = schema.validate_field("endDate", end_date)
            self.end_date_jalali = result.get("end_date_jalali")
        elif start_date is not None:
            self.values.pop("endDate", None)
            self.end_date_jalali = None

        time_ref = result.get("time_ref")
        if time_ref:
            self.values["timeRef"] = schema.validate_field("timeRef", time_ref)
        elif start_date is not None:
            self.values.pop("timeRef", None)

        self.dates_validated = bool(start_date and end_date)

    def required_missing(self) -> str | None:
        if not self.values.get("city"):
            return "city"
        if not self.values.get("guestCount"):
            return "guestCount"
        if not self.values.get("startDate"):
            return "startDate"
        if not self.values.get("endDate"):
            return "endDate"
        return None

    @property
    def complete(self) -> bool:
        return (
            self.required_missing() is None
            and self.dates_validated
            and bool(self.start_date_jalali and self.end_date_jalali)
            and self.blocking_error is None
        )

    def payload(self, schema: FormSchema) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for name in FIELD_ORDER:
            if name not in self.values:
                continue
            value = self.values[name]
            if value in (None, "", []):
                continue
            payload[name] = schema.validate_field(name, value)
            if name == "startDate":
                payload["startDateJalali"] = self.start_date_jalali
            elif name == "endDate":
                payload["endDateJalali"] = self.end_date_jalali
        return payload

    def snapshot(self) -> dict[str, Any]:
        return {
            **self.values,
            "_startDateJalali": self.start_date_jalali,
            "_endDateJalali": self.end_date_jalali,
            "_datesValidated": self.dates_validated,
        }


class BookingInterpreter(Protocol):
    def interpret(
        self,
        user_message: str,
        current_state: dict[str, Any],
        recent_history: list[dict[str, str]],
        expected_field: str | None,
    ) -> dict[str, Any]: ...


class OpenAIBookingInterpreter:
    """One forced strict function call for full natural-language understanding."""

    def __init__(
        self,
        schema: FormSchema,
        model: str = OPENAI_MODEL,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.schema = schema
        self.model = model
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The openai package is not installed. Run pip install -r requirements.txt."
                ) from exc
            resolved_key = api_key or OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
            if not resolved_key:
                raise ValueError("OPENAI_API_KEY is not set.")
            client_options: dict[str, Any] = {"api_key": resolved_key}
            if OPENAI_BASE_URL:
                client_options["base_url"] = OPENAI_BASE_URL
            client = OpenAI(**client_options)
        self.client = client
        self.tool = schema.interpretation_tool_schema()

    def interpret(
        self,
        user_message: str,
        current_state: dict[str, Any],
        recent_history: list[dict[str, str]],
        expected_field: str | None,
    ) -> dict[str, Any]:
        context = (
            "CURRENT_STATE_JSON:\n"
            + json.dumps(current_state, ensure_ascii=False, separators=(",", ":"))
            + "\n\nEXPECTED_FIELD:\n"
            + (expected_field or "none")
            + "\n\nRECENT_CONVERSATION_JSON:\n"
            + json.dumps(recent_history[-8:], ensure_ascii=False, separators=(",", ":"))
            + "\n\nLATEST_USER_MESSAGE:\n"
            + user_message
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": INTERPRETATION_SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            tools=[self.tool],
            tool_choice={
                "type": "function",
                "function": {"name": "interpret_booking_message"},
            },
            parallel_tool_calls=False,
            stream=False,
            max_completion_tokens=1400,
        )
        try:
            message = response.choices[0].message
            calls = message.tool_calls or []
        except (AttributeError, IndexError, TypeError) as exc:
            raise InterpretationError(
                "The interpreter response has an invalid shape."
            ) from exc
        if len(calls) != 1 or calls[0].function.name != "interpret_booking_message":
            raise InterpretationError(
                "The interpreter did not return exactly one expected tool call."
            )
        try:
            arguments = json.loads(calls[0].function.arguments)
        except json.JSONDecodeError as exc:
            raise InterpretationError("Interpreter arguments are not valid JSON.") from exc
        if not isinstance(arguments, dict):
            raise InterpretationError("Interpreter arguments must be an object.")
        required = set(
            self.tool["function"]["parameters"].get("required", [])
        )
        supplied = set(arguments)
        if supplied != required:
            missing = sorted(required - supplied)
            extra = sorted(supplied - required)
            raise InterpretationError(
                "Interpreter arguments do not match the strict schema; "
                f"missing={missing}, extra={extra}."
            )
        return arguments


class FAQResponder(Protocol):
    def answer(
        self,
        user_message: str,
        faq_topic: str,
        recent_history: list[dict[str, str]],
    ) -> dict[str, Any]: ...


class RulesKnowledgeBase:
    """Load the authoritative Mihmansho rules document once at startup."""

    def __init__(self, path: str | Path = RULES_PATH) -> None:
        self.path = Path(path)
        try:
            text = self.path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise FAQError(
                f"Could not read the FAQ rules document: {self.path}"
            ) from exc

        if not text:
            raise FAQError("The FAQ rules document is empty.")

        self.text = text
        self.section_titles = self._extract_section_titles(text)

    @staticmethod
    def _extract_section_titles(text: str) -> tuple[str, ...]:
        titles: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            title = line.rstrip(":：").strip()
            is_heading = (
                (len(title) <= 120 and line.endswith((":", "：")))
                or title == "قوانین و مقررات"
                or title.startswith("قوانین میهمانان")
                or title.startswith("قوانین میزبان")
                or title.startswith("سلب مسولیت")
                or title.startswith("سلب مسئولیت")
            )
            if is_heading and title not in titles:
                titles.append(title)

        return tuple(titles) or ("قوانین و مقررات",)


class OpenAIFAQResponder:
    """Generate grounded Persian FAQ answers from ``rules.txt`` only."""

    def __init__(
        self,
        model: str = OPENAI_MODEL,
        api_key: str | None = None,
        rules_path: str | Path = RULES_PATH,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.knowledge = RulesKnowledgeBase(rules_path)

        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The openai package is not installed. "
                    "Run pip install -r requirements.txt."
                ) from exc

            resolved_key = api_key or OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
            if not resolved_key:
                raise ValueError("OPENAI_API_KEY is not set.")

            client_options: dict[str, Any] = {"api_key": resolved_key}
            if OPENAI_BASE_URL:
                client_options["base_url"] = OPENAI_BASE_URL
            client = OpenAI(**client_options)

        self.client = client
        self.tool = self._answer_tool_schema()

    def _answer_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "answer_mihmansho_faq",
                "description": (
                    "Answer a Mihmansho FAQ only from the supplied rules "
                    "document and identify the supporting sections."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "supported": {
                            "type": "boolean",
                            "description": (
                                "True only when RULES_DOCUMENT contains enough "
                                "information to answer the question."
                            ),
                        },
                        "answer": {
                            "type": "string",
                            "description": "A concise, grounded Persian answer.",
                        },
                        "source_sections": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": list(self.knowledge.section_titles),
                            },
                            "description": (
                                "Only the rules sections that directly support "
                                "the answer. Empty when supported is false."
                            ),
                        },
                    },
                    "required": ["supported", "answer", "source_sections"],
                    "additionalProperties": False,
                },
            },
        }

    @staticmethod
    def _compact_history(
        recent_history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        compact: list[dict[str, str]] = []
        for item in recent_history[-6:]:
            role = item.get("role")
            content = item.get("content")
            if role not in {"user", "assistant"} or not isinstance(content, str):
                continue
            compact.append({"role": role, "content": content[:1500]})
        return compact

    def answer(
        self,
        user_message: str,
        faq_topic: str,
        recent_history: list[dict[str, str]],
    ) -> dict[str, Any]:
        if faq_topic not in FAQ_TOPICS or faq_topic == "none":
            raise FAQError(f"Invalid FAQ topic: {faq_topic}")

        context = (
            "FAQ_TOPIC:\n"
            + faq_topic
            + "\n\nRECENT_CONVERSATION_JSON:\n"
            + json.dumps(
                self._compact_history(recent_history),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n\nLATEST_USER_MESSAGE:\n"
            + user_message
            + "\n\nUNSUPPORTED_MESSAGE:\n"
            + FAQ_NOT_FOUND_MESSAGE
            + "\n\nRULES_DOCUMENT:\n"
            + self.knowledge.text
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": FAQ_SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            tools=[self.tool],
            tool_choice={
                "type": "function",
                "function": {"name": "answer_mihmansho_faq"},
            },
            parallel_tool_calls=False,
            stream=False,
            max_completion_tokens=900,
        )

        try:
            message = response.choices[0].message
            calls = message.tool_calls or []
        except (AttributeError, IndexError, TypeError) as exc:
            raise FAQError("The FAQ response has an invalid shape.") from exc

        if len(calls) != 1 or calls[0].function.name != "answer_mihmansho_faq":
            raise FAQError("The FAQ responder did not call the expected tool.")

        try:
            result = json.loads(calls[0].function.arguments)
        except json.JSONDecodeError as exc:
            raise FAQError("FAQ arguments are not valid JSON.") from exc

        if not isinstance(result, dict):
            raise FAQError("FAQ arguments must be an object.")

        supported = result.get("supported") is True
        answer = result.get("answer")
        sources = result.get("source_sections")
        if not isinstance(answer, str) or not answer.strip():
            raise FAQError("FAQ answer is empty.")
        if not isinstance(sources, list):
            raise FAQError("FAQ source sections must be an array.")

        allowed_sources = set(self.knowledge.section_titles)
        clean_sources = list(
            dict.fromkeys(
                source
                for source in sources
                if isinstance(source, str) and source in allowed_sources
            )
        )

        if not supported:
            return {
                "supported": False,
                "answer": FAQ_NOT_FOUND_MESSAGE,
                "source_sections": [],
            }

        return {
            "supported": True,
            "answer": answer.strip(),
            "source_sections": clean_sources,
        }


class BookingAgent:
    def __init__(
        self,
        model: str = OPENAI_MODEL,
        api_key: str | None = None,
        schema_path: str | Path = FORM_SCHEMA_PATH,
        tools: Tools | None = None,
        interpreter: BookingInterpreter | None = None,
        faq_responder: FAQResponder | None = None,
        rules_path: str | Path = RULES_PATH,
        debug_tool_calls: bool = DEBUG_TOOL_CALLS,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.rules_path = Path(rules_path)
        self.schema = FormSchema(schema_path)
        self.tools = tools or Tools()
        self.interpreter = interpreter or OpenAIBookingInterpreter(
            schema=self.schema,
            model=model,
            api_key=api_key,
        )
        self.faq_responder = faq_responder
        self.debug_tool_calls = debug_tool_calls
        self.state = BookingState()
        self.history: list[dict[str, str]] = []
        self.last_interpretation: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self.last_intent: str | None = None
        self.last_faq_topic: str = "none"
        self.last_faq_answered = False
        self.last_faq_sources: list[str] = []

    def ask(self, user_message: str) -> str:
        with self._lock:
            return self._ask_locked(user_message)

    def _ask_locked(self, user_message: str) -> str:
        if not user_message or not user_message.strip():
            raise ValueError("پیام کاربر نمی‌تواند خالی باشد.")

        message = user_message.strip()
        recent_history = list(self.history)
        expected_field = self._expected_field()
        self.history.append({"role": "user", "content": message})
        social_kind = self._pure_social_kind(message)
        interpretation: dict[str, Any] | None = None
        faq_topic = "none"
        faq_answer: str | None = None
        interpretation_failure_message: str | None = None

        self.last_intent = social_kind
        self.last_faq_topic = "none"
        self.last_faq_answered = False
        self.last_faq_sources = []

        if social_kind is None:
            try:
                interpretation = self.interpreter.interpret(
                    message,
                    self.state.snapshot(),
                    recent_history,
                    expected_field,
                )
                self.last_interpretation = interpretation
            except InterpretationError as exc:
                logger.warning(
                    "Invalid interpretation output: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                interpretation_failure_message = GENERIC_RETRY_MESSAGE
            except Exception as exc:
                logger.exception(
                    "Interpreter service failure: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                interpretation_failure_message = SERVICE_UNAVAILABLE_MESSAGE

        current: dict[str, Any] | None = None
        current_answer: str | None = None
        clarification_question: str | None = None
        conversation_kind = social_kind

        if interpretation is not None:
            conversation_kind = interpretation.get("conversation_kind")
            if conversation_kind not in {
                "booking_update",
                "faq",
                "greeting",
                "thanks",
                "current_datetime_question",
                "side_question",
            }:
                conversation_kind = "side_question"

            candidate_topic = interpretation.get("faq_topic", "none")
            if candidate_topic in FAQ_TOPICS:
                faq_topic = candidate_topic

            self.last_intent = conversation_kind
            self.last_faq_topic = faq_topic

            # A pure FAQ/side/social question can never mutate booking state.
            # A mixed FAQ + booking message is classified as booking_update and
            # therefore still commits its validated booking fields.
            if conversation_kind == "booking_update":
                clear_fields = interpretation.get("clear_fields")
                if isinstance(clear_fields, list):
                    self.state.clear_fields(clear_fields)

                self._apply_non_date_interpretation(interpretation)

                date_intent = interpretation.get("date_intent")
                if isinstance(date_intent, dict):
                    date_intent = self._prepare_date_intent(
                        date_intent,
                        expected_field=expected_field,
                        user_message=message,
                    )
                    current = self._run_tool("get_current_datetime")
                    self._process_date_intent(date_intent, current)

            current_request = interpretation.get("current_datetime_request")
            if current_request in {"date", "time", "weekday", "datetime"}:
                if current is None:
                    current = self._run_tool("get_current_datetime")
                current_answer = self._format_current_answer(current_request, current)

            if (
                conversation_kind == "booking_update"
                and interpretation.get("clarification_needed")
            ):
                candidate = interpretation.get("clarification_question")
                if isinstance(candidate, str) and candidate.strip():
                    clarification_question = candidate.strip()

            if faq_topic != "none":
                faq_answer = self._answer_faq(
                    message,
                    faq_topic,
                    recent_history,
                )

        self._validate_complete_dates(current)
        reply = self._render_reply(
            faq_answer=faq_answer,
            current_answer=current_answer,
            conversation_kind=conversation_kind,
            interpretation_failure_message=interpretation_failure_message,
            clarification_question=clarification_question,
        )
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _get_faq_responder(self) -> FAQResponder:
        if self.faq_responder is not None:
            return self.faq_responder

        shared_client = None
        if isinstance(self.interpreter, OpenAIBookingInterpreter):
            shared_client = self.interpreter.client

        self.faq_responder = OpenAIFAQResponder(
            model=self.model,
            api_key=self.api_key,
            rules_path=self.rules_path,
            client=shared_client,
        )
        return self.faq_responder

    def _answer_faq(
        self,
        user_message: str,
        faq_topic: str,
        recent_history: list[dict[str, str]],
    ) -> str:
        try:
            result = self._get_faq_responder().answer(
                user_message,
                faq_topic,
                recent_history,
            )
        except Exception as exc:
            logger.exception(
                "FAQ service failure: %s: %s",
                type(exc).__name__,
                exc,
            )
            self.last_faq_answered = False
            self.last_faq_sources = []
            return FAQ_SERVICE_UNAVAILABLE_MESSAGE

        answer = result.get("answer")
        supported = result.get("supported") is True
        sources = result.get("source_sections")

        self.last_faq_answered = supported
        self.last_faq_sources = (
            list(sources)
            if isinstance(sources, list)
            else []
        )

        if not isinstance(answer, str) or not answer.strip():
            self.last_faq_answered = False
            self.last_faq_sources = []
            return FAQ_NOT_FOUND_MESSAGE
        return answer.strip()

    def _expected_field(self) -> str | None:
        """Return the field the backend is currently waiting for."""

        if self.state.blocking_field:
            return self.state.blocking_field
        return self.state.required_missing()

    def _prepare_date_intent(
        self,
        date_intent: dict[str, Any],
        *,
        expected_field: str | None,
        user_message: str,
    ) -> dict[str, Any]:
        """Normalize language slips and protect state-aware date roles.

        The function schema guides the model toward the right field, while this
        backend guard makes the invariant deterministic: a standalone date that
        answers the checkout question cannot overwrite an existing check-in.
        """

        prepared = deepcopy(date_intent)
        raw_text = str(prepared.get("raw_text") or user_message)

        for field_name in ("start", "end"):
            point = prepared.get(field_name)
            if not isinstance(point, dict) or point.get("kind") != "weekday":
                continue
            source_text = str(point.get("source_text") or "")
            inferred = (
                infer_persian_weekday(source_text)
                or infer_persian_weekday(raw_text)
                or infer_persian_weekday(user_message)
            )
            if inferred:
                point["weekday"] = inferred

        normalized_message = normalize_persian(user_message).lower()
        explicit_checkin = bool(
            re.search(
                r"(?:تاریخ\s*)?ورود|شروع\s+اقامت|چک\s*این|check\s*in",
                normalized_message,
            )
        )
        explicit_checkout = bool(
            re.search(
                r"(?:تاریخ\s*)?خروج|پایان\s+اقامت|چک\s*اوت|check\s*out",
                normalized_message,
            )
        )

        start_point = prepared.get("start")
        end_point = prepared.get("end")

        if (
            expected_field == "endDate"
            and self.state.values.get("startDate")
            and start_point is not None
            and end_point is None
            and not explicit_checkin
        ):
            prepared["end"] = start_point
            prepared["start"] = None
        elif (
            expected_field == "startDate"
            and start_point is None
            and end_point is not None
            and not explicit_checkout
        ):
            prepared["start"] = end_point
            prepared["end"] = None

        if self.debug_tool_calls:
            print(
                "\n[PREPARED DATE INTENT]\n"
                + json.dumps(prepared, ensure_ascii=False, indent=2)
            )
        return prepared

    def _process_date_intent(
        self,
        date_intent: dict[str, Any],
        current: dict[str, Any],
    ) -> None:
        result = self._run_tool(
            "resolve_date_intent",
            date_intent=date_intent,
            known_start_date=self.state.values.get("startDate"),
            known_duration=self.state.values.get("duration"),
            reference_date=current["date"],
        )

        if not result.get("valid"):
            code = result.get("error_code") or ""
            self.state.blocking_error = result.get("message_fa") or "تاریخ معتبر نیست."
            self.state.blocking_field = (
                "startDate"
                if code in {"start_date_in_past", "invalid_start_intent", "end_without_start"}
                else "endDate"
            )
            return

        self.state.apply_date_result(result, self.schema)
        if self.state.blocking_field in {"startDate", "endDate"}:
            self.state.blocking_error = None
            self.state.blocking_field = None

    def _apply_non_date_interpretation(self, update: dict[str, Any]) -> None:
        guest_count = update.get("guestCount")
        if guest_count is not None:
            validation = self._run_tool("validate_guest_count", count=guest_count)
            if not validation.get("valid"):
                update = dict(update)
                update["guestCount"] = None
                self.state.blocking_error = validation.get("message_fa")
                self.state.blocking_field = "guestCount"
            elif self.state.blocking_field == "guestCount":
                self.state.blocking_error = None
                self.state.blocking_field = None

        errors = self.state.apply_non_date_update(update, self.schema)
        if errors and self.state.blocking_error is None:
            self.state.blocking_error = GENERIC_RETRY_MESSAGE
            self.state.blocking_field = None

        min_price = self.state.values.get("minPrice")
        max_price = self.state.values.get("maxPrice")
        if min_price is not None and max_price is not None and min_price > max_price:
            self.state.blocking_error = "حداقل قیمت نمی‌تواند بیشتر از حداکثر قیمت باشد."
            self.state.blocking_field = "maxPrice"
        elif self.state.blocking_field == "maxPrice":
            self.state.blocking_error = None
            self.state.blocking_field = None

    def _validate_complete_dates(self, current: dict[str, Any] | None) -> None:
        start = self.state.values.get("startDate")
        end = self.state.values.get("endDate")
        if not start or not end or self.state.dates_validated:
            return
        if current is None:
            current = self._run_tool("get_current_datetime")
        validation = self._run_tool(
            "validate_booking_dates",
            start_date=start,
            end_date=end,
            current_date=current["date"],
        )
        if validation.get("valid"):
            self.state.values["duration"] = validation["nights"]
            self.state.dates_validated = True
        else:
            self.state.blocking_error = validation.get("message_fa")
            self.state.blocking_field = "endDate"

    def _render_reply(
        self,
        *,
        faq_answer: str | None,
        current_answer: str | None,
        conversation_kind: str | None,
        interpretation_failure_message: str | None,
        clarification_question: str | None,
    ) -> str:
        if self.state.blocking_error:
            question = self._question_for(self.state.blocking_field)
            parts = [
                part
                for part in (current_answer, self.state.blocking_error, question)
                if part
            ]
            return self._merge_reply(faq_answer, " ".join(parts))

        if clarification_question:
            clarification_reply = " ".join(
                part for part in (current_answer, clarification_question) if part
            )
            return self._merge_reply(faq_answer, clarification_reply)

        if interpretation_failure_message:
            next_question = self._question_for(self.state.required_missing())
            failure_reply = " ".join(
                part
                for part in (
                    current_answer,
                    interpretation_failure_message,
                    next_question,
                )
                if part
            )
            return self._merge_reply(faq_answer, failure_reply)

        if self.state.complete:
            if conversation_kind == "faq":
                return faq_answer or FAQ_NOT_FOUND_MESSAGE

            if current_answer and conversation_kind == "current_datetime_question":
                return current_answer

            if conversation_kind == "greeting":
                return "سلام! خوش آمدید."

            if conversation_kind == "thanks":
                return "خواهش می‌کنم."

            payload = self.state.payload(self.schema)

            try:
                from mihmansho_crawler import crawl_mihmansho

                search_url = build_search_url(payload)

                result = crawl_mihmansho(
                    search_url,
                    max_pages=1,
                    delay_seconds=0,
                )

                table_markdown = format_listings_markdown(result)

                payload_json = json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2,
                )

                search_reply = (
                    "اطلاعات نهایی رزرو:\n\n"
                    f"```json\n{payload_json}\n```\n\n"
                    f"{table_markdown}"
                )
                return self._merge_reply(faq_answer, search_reply)

            except Exception as exc:
                logger.exception("Crawler error: %s", exc)

                payload_json = json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2,
                )

                search_reply = (
                    "اطلاعات نهایی رزرو:\n\n"
                    f"```json\n{payload_json}\n```\n\n"
                    "اطلاعات تأیید شد، اما دریافت فهرست اقامتگاه‌ها "
                    "در حال حاضر با مشکل مواجه شده است."
                )
                return self._merge_reply(faq_answer, search_reply)

        missing = self.state.required_missing()
        next_question = self._question_for(missing)
        prefix = current_answer

        if conversation_kind == "greeting":
            prefix = "سلام! خوش آمدید."
        elif conversation_kind == "thanks":
            prefix = "خواهش می‌کنم."
        elif conversation_kind == "side_question" and current_answer is None:
            prefix = "من برای جست‌وجو و رزرو اقامتگاه در خدمت شما هستم."

        booking_reply = " ".join(
            part for part in (prefix, next_question) if part
        )
        return self._merge_reply(faq_answer, booking_reply)

    @staticmethod
    def _merge_reply(*parts: str | None) -> str:
        return "\n\n".join(
            part.strip()
            for part in parts
            if isinstance(part, str) and part.strip()
        )

    @staticmethod
    def _format_current_answer(request: str, current: dict[str, Any]) -> str:
        date_text = BookingAgent._display_jalali(current.get("date_jalali"))
        if request == "weekday":
            return f"امروز {current['weekday_name_fa']} است."
        if request == "date":
            return f"تاریخ امروز {date_text} است."
        if request == "time":
            return f"ساعت اکنون {BookingAgent._fa(current['time'])} است."
        return (
            f"امروز {current['weekday_name_fa']}، {date_text} است و ساعت "
            f"{BookingAgent._fa(current['time'])} است."
        )

    @staticmethod
    def _question_for(field_name: str | None) -> str | None:
        if field_name in PERSIAN_QUESTIONS:
            return PERSIAN_QUESTIONS[field_name]
        if field_name == "guestCount":
            return "لطفاً تعداد صحیح مهمان‌ها را بفرمایید؟"
        if field_name == "maxPrice":
            return "حداکثر بودجه را دوباره می‌فرمایید؟"
        return None

    @staticmethod
    def _pure_social_kind(message: str) -> str | None:
        text = normalize_persian(message).lower()
        greetings = {
            "سلام",
            "درود",
            "سلام وقت بخیر",
            "صبح بخیر",
            "عصر بخیر",
            "شب بخیر",
        }
        thanks = {"ممنون", "مرسی", "سپاس", "متشکرم", "خیلی ممنون"}
        if text in greetings:
            return "greeting"
        if text in thanks:
            return "thanks"
        return None

    @staticmethod
    def _fa(value: Any) -> str:
        return str(value).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))

    @staticmethod
    def _display_jalali(value: str | None) -> str:
        if not value:
            return "تاریخ نامشخص"
        return BookingAgent._fa(value.replace("-", "/"))

    def _run_tool(self, name: str, **arguments: Any) -> dict[str, Any]:
        function = getattr(self.tools, name)
        result = function(**arguments)
        if self.debug_tool_calls:
            print(
                f"\n[TOOL] {name}\n"
                f"[ARGS] {arguments}\n"
                f"[RESULT] {result}\n"
            )
        return result

    def get_history(self) -> list[dict[str, str]]:
        return list(self.history)

    def get_state(self) -> dict[str, Any]:
        return self.state.snapshot()

    def get_payload(self) -> dict[str, Any] | None:
        return self.state.payload(self.schema) if self.state.complete else None

    def get_intent(self) -> str | None:
        return self.last_intent

    def get_faq_topic(self) -> str:
        return self.last_faq_topic

    def get_faq_answered(self) -> bool:
        return self.last_faq_answered

    def get_faq_sources(self) -> list[str]:
        return list(self.last_faq_sources)

    @property
    def is_complete(self) -> bool:
        return self.state.complete

    def clear_history(self) -> None:
        with self._lock:
            self.state = BookingState()
            self.history = []
            self.last_interpretation = None
            self.last_intent = None
            self.last_faq_topic = "none"
            self.last_faq_answered = False
            self.last_faq_sources = []


__all__ = [
    "BookingAgent",
    "BookingState",
    "FAQResponder",
    "FormSchema",
    "OpenAIBookingInterpreter",
    "OpenAIFAQResponder",
    "RulesKnowledgeBase",
]
