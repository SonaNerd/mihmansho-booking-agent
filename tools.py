"""Deterministic clock, calendar conversion, and validation tools for V5.

The LLM supplies semantic date intent. This module never guesses language; it
converts that structured intent against the real clock and validates the final
booking dates. The V3 text resolver remains available as a compatibility aid.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from config import MAX_GUESTS, TIMEZONE


_DIGIT_TABLE = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

_NUMBER_WORDS = {
    "صفر": 0,
    "یک": 1,
    "یه": 1,
    "دو": 2,
    "سه": 3,
    "چهار": 4,
    "پنج": 5,
    "شش": 6,
    "هفت": 7,
    "هشت": 8,
    "نه": 9,
    "ده": 10,
    "یازده": 11,
    "دوازده": 12,
    "سیزده": 13,
    "چهارده": 14,
    "پانزده": 15,
    "شانزده": 16,
    "هفده": 17,
    "هجده": 18,
    "نوزده": 19,
    "بیست": 20,
    "سی": 30,
    "چهل": 40,
    "پنجاه": 50,
    "شصت": 60,
    "هفتاد": 70,
    "هشتاد": 80,
    "نود": 90,
    "صد": 100,
}

# Python weekday indexes: Monday=0 ... Sunday=6.
_WEEKDAYS = {
    "دوشنبه": 0,
    "سه شنبه": 1,
    "چهارشنبه": 2,
    "چهار شنبه": 2,
    "پنجشنبه": 3,
    "پنج شنبه": 3,
    "جمعه": 4,
    "شنبه": 5,
    "یکشنبه": 6,
    "یک شنبه": 6,
}

_JALALI_MONTHS = {
    "فروردین": 1,
    "اردیبهشت": 2,
    "خرداد": 3,
    "تیر": 4,
    "مرداد": 5,
    "شهریور": 6,
    "مهر": 7,
    "آبان": 8,
    "آذر": 9,
    "دی": 10,
    "بهمن": 11,
    "اسفند": 12,
}

_ENGLISH_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_INTENT_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_NUMBER_ATOM = "|".join(
    sorted(map(re.escape, _NUMBER_WORDS), key=len, reverse=True)
)
_NUMBER_PATTERN = (
    rf"(?:\d+|(?:{_NUMBER_ATOM})(?:\s+و\s+(?:{_NUMBER_ATOM}))*)"
)
_WEEKDAY_PATTERN = "|".join(
    sorted(map(re.escape, _WEEKDAYS), key=len, reverse=True)
)
_JALALI_MONTH_PATTERN = "|".join(
    sorted(map(re.escape, _JALALI_MONTHS), key=len, reverse=True)
)
_ENGLISH_MONTH_PATTERN = "|".join(
    sorted(map(re.escape, _ENGLISH_MONTHS), key=len, reverse=True)
)
_JALALI_DATE_PATTERN = (
    rf"(?P<day>{_NUMBER_PATTERN})\s*"
    rf"(?P<month>{_JALALI_MONTH_PATTERN})"
    rf"(?:\s+(?P<year>\d{{4}}))?"
)


def normalize_persian(value: str) -> str:
    value = value.translate(_DIGIT_TABLE)
    value = value.replace("ي", "ی").replace("ك", "ک")
    value = value.replace("\u200c", " ")
    value = re.sub(r"[\u064b-\u065f\u0670]", "", value)
    value = re.sub(r"[،,؛;؟?!()\[\]{}]", " ", value)
    # Users commonly write this compound relative date with no space, a normal
    # space, or a zero-width non-joiner. Keep one canonical form so the generic
    # tomorrow check cannot misclassify the day-after-tomorrow form.
    value = re.sub(r"(?<!\S)پس\s*فردا(?!\S)", "پس فردا", value)
    return re.sub(r"\s+", " ", value).strip()


def infer_persian_weekday(value: str) -> str | None:
    """Return a canonical weekday for confident Persian spellings/typos.

    This is intentionally conservative. It fixes known high-confidence variants
    without fuzzy-matching arbitrary words to weekdays.
    """

    text = normalize_persian(value).lower()
    patterns = (
        (r"(?<!\S)چهار\s*شنبه(?!\S)", "wednesday"),
        (r"(?<!\S)پنج\s*شنبه(?!\S)", "thursday"),
        (r"(?<!\S)سه\s*(?:شنبه|نشبه|شبه|شمبه)(?!\S)", "tuesday"),
        (r"(?<!\S)دو\s*شنبه(?!\S)", "monday"),
        (r"(?<!\S)یک\s*شنبه(?!\S)", "sunday"),
        (r"(?<!\S)جمعه(?!\S)", "friday"),
        (r"(?<!\S)شنبه(?!\S)", "saturday"),
    )
    for pattern, weekday in patterns:
        if re.search(pattern, text):
            return weekday
    return None


def _parse_number(value: str) -> int | None:
    value = normalize_persian(value)
    if value.isdigit():
        return int(value)

    parts = [part for part in value.split() if part != "و"]
    if not parts or any(part not in _NUMBER_WORDS for part in parts):
        return None
    return sum(_NUMBER_WORDS[part] for part in parts)


def _parse_gregorian(value: str) -> date:
    normalized = normalize_persian(value).replace("/", "-")
    return datetime.strptime(normalized, "%Y-%m-%d").date()


def _to_jalali(value: date | None) -> str | None:
    """Convert Gregorian date to Jalali without a third-party dependency."""

    if value is None:
        return None

    days_before_month = [
        0,
        31,
        59,
        90,
        120,
        151,
        181,
        212,
        243,
        273,
        304,
        334,
    ]
    gy, gm, gd = value.year, value.month, value.day

    if gy > 1600:
        jy = 979
        gy -= 1600
    else:
        jy = 0
        gy -= 621

    adjusted_year = gy + 1 if gm > 2 else gy
    days = (
        365 * gy
        + (adjusted_year + 3) // 4
        - (adjusted_year + 99) // 100
        + (adjusted_year + 399) // 400
        - 80
        + gd
        + days_before_month[gm - 1]
    )
    jy += 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461

    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365

    if days < 186:
        jm = 1 + days // 31
        jd = 1 + days % 31
    else:
        jm = 7 + (days - 186) // 30
        jd = 1 + (days - 186) % 30

    return f"{jy:04d}-{jm:02d}-{jd:02d}"


def _jalali_to_gregorian(jy: int, jm: int, jd: int) -> date:
    original = f"{jy:04d}-{jm:02d}-{jd:02d}"
    if not 1 <= jm <= 12 or not 1 <= jd <= 31:
        raise ValueError("Invalid Jalali date")
    if jm >= 7 and jd > 30:
        raise ValueError("Invalid Jalali date")

    if jy > 979:
        gy = 1600
        working_year = jy - 979
    else:
        gy = 621
        working_year = jy

    days = (
        365 * working_year
        + (working_year // 33) * 8
        + ((working_year % 33) + 3) // 4
        + 78
        + jd
    )
    days += (jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186

    gy += 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        gy += 100 * ((days - 1) // 36524)
        days = (days - 1) % 36524
        if days >= 365:
            days += 1

    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365

    day_of_year = days + 1
    month_lengths = [
        0,
        31,
        29 if calendar.isleap(gy) else 28,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ]
    gm = 1
    while day_of_year > month_lengths[gm]:
        day_of_year -= month_lengths[gm]
        gm += 1

    result = date(gy, gm, day_of_year)
    # The round trip also rejects an invalid Esfand 30.
    if _to_jalali(result) != original:
        raise ValueError("Invalid Jalali date")
    return result


def _inferred_year_date(
    month: int,
    day: int,
    today: date,
    year: int | None,
) -> tuple[date | None, str | None]:
    candidate_year = year or today.year
    try:
        result = date(candidate_year, month, day)
    except ValueError:
        return None, "invalid_gregorian_date"
    if year is None and result < today:
        try:
            result = date(candidate_year + 1, month, day)
        except ValueError:
            return None, "invalid_gregorian_date"
    return result, "explicit_english_date" if year else "inferred_english_date"


def _parse_english_date(text: str, today: date) -> tuple[date | None, str | None]:
    lower = text.lower()
    day_first = re.search(
        rf"(?<!\w)(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+"
        rf"(?P<month>{_ENGLISH_MONTH_PATTERN})"
        rf"(?:\s+(?P<year>\d{{4}}))?(?!\w)",
        lower,
    )
    month_first = re.search(
        rf"(?<!\w)(?P<month>{_ENGLISH_MONTH_PATTERN})\s+"
        rf"(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
        rf"(?:\s+(?P<year>\d{{4}}))?(?!\w)",
        lower,
    )
    match = day_first or month_first
    if not match:
        return None, None
    year = int(match.group("year")) if match.group("year") else None
    return _inferred_year_date(
        _ENGLISH_MONTHS[match.group("month")],
        int(match.group("day")),
        today,
        year,
    )


def _parse_jalali_named_date(
    text: str,
    today: date,
    default_year: int | None = None,
    not_before: date | None = None,
) -> tuple[date | None, str | None]:
    match = re.search(_JALALI_DATE_PATTERN, text)
    if not match:
        return None, None

    day = _parse_number(match.group("day"))
    month = _JALALI_MONTHS[match.group("month")]
    supplied_year = match.group("year")
    if day is None:
        return None, "invalid_jalali_date"

    current_jy = int((_to_jalali(today) or "0").split("-", 1)[0])
    jy = int(supplied_year) if supplied_year else default_year or current_jy
    try:
        result = _jalali_to_gregorian(jy, month, day)
    except ValueError:
        return None, "invalid_jalali_date"

    lower_bound = not_before or today
    if not supplied_year and result < lower_bound:
        try:
            result = _jalali_to_gregorian(jy + 1, month, day)
        except ValueError:
            return None, "invalid_jalali_date"
    method = "explicit_jalali_date" if supplied_year else "inferred_jalali_date"
    return result, method


def _parse_numeric_date(text: str) -> tuple[date | None, str | None]:
    match = re.search(
        r"(?<!\d)(?P<year>\d{4})[/-](?P<month>\d{1,2})"
        r"[/-](?P<day>\d{1,2})(?!\d)",
        text,
    )
    if not match:
        return None, None

    year = int(match.group("year"))
    month = int(match.group("month"))
    day = int(match.group("day"))
    try:
        if 1200 <= year <= 1600:
            return _jalali_to_gregorian(year, month, day), "numeric_jalali_date"
        return date(year, month, day), "numeric_gregorian_date"
    except ValueError:
        method = "invalid_jalali_date" if year <= 1600 else "invalid_gregorian_date"
        return None, method


def _week_context(text: str) -> str | None:
    if re.search(r"هفته(?:\s+ی)?\s+(?:بعد|بعدی|دیگه|آینده)", text):
        return "next"
    if re.search(r"(?:این|همین)\s+هفته|هفته\s+جاری", text):
        return "current"
    return None


def _iranian_week_start(value: date) -> date:
    return value - timedelta(days=(value.weekday() - 5) % 7)


def _find_weekday(text: str) -> int | None:
    match = re.search(
        rf"(?<!\S)(?P<weekday>{_WEEKDAY_PATTERN})(?!\S)",
        text,
    )
    return _WEEKDAYS[match.group("weekday")] if match else None


def _resolve_date_point(
    text: str,
    today: date,
    week_context: str | None = None,
) -> tuple[date | None, str | None]:
    text = normalize_persian(text)

    numeric_date, numeric_method = _parse_numeric_date(text)
    if numeric_method is not None:
        return numeric_date, numeric_method

    jalali_date, jalali_method = _parse_jalali_named_date(text, today)
    if jalali_method is not None:
        return jalali_date, jalali_method

    english_date, english_method = _parse_english_date(text, today)
    if english_method is not None:
        return english_date, english_method

    if "پس فردا" in text:
        return today + timedelta(days=2), "day_after_tomorrow"
    if "فردا" in text:
        return today + timedelta(days=1), "tomorrow"
    if "امروز" in text or "امشب" in text:
        return today, "today"

    days_match = re.search(
        rf"(?P<number>{_NUMBER_PATTERN})\s*روز\s*(?:دیگر|دیگه|بعد)",
        text,
    )
    if days_match:
        days = _parse_number(days_match.group("number"))
        if days is not None:
            return today + timedelta(days=days), "days_later"

    context = week_context or _week_context(text)
    if "آخر هفته" in text:
        week_start = _iranian_week_start(today)
        if context == "next":
            return week_start + timedelta(days=12), "next_weekend"
        if context == "current":
            return week_start + timedelta(days=5), "weekend"
        difference = (3 - today.weekday()) % 7
        return today + timedelta(days=difference), "weekend"

    target_weekday = _find_weekday(text)
    if target_weekday is not None:
        week_start = _iranian_week_start(today)
        iranian_offset = (target_weekday - 5) % 7
        if context == "next":
            return (
                week_start + timedelta(days=7 + iranian_offset),
                "weekday_next_week",
            )
        if context == "current":
            return week_start + timedelta(days=iranian_offset), "weekday_current_week"
        difference = (target_weekday - today.weekday()) % 7
        return today + timedelta(days=difference or 7), "next_weekday"

    if context == "next":
        return _iranian_week_start(today) + timedelta(days=7), "next_week"
    return None, None


def _resolve_range_end(
    text: str,
    today: date,
    start: date,
    week_context: str | None,
) -> tuple[date | None, str | None]:
    text = normalize_persian(text)

    relative_to_start = re.search(
        rf"(?P<number>{_NUMBER_PATTERN})\s*روز\s*بعد",
        text,
    )
    if relative_to_start:
        days = _parse_number(relative_to_start.group("number"))
        if days is not None:
            return start + timedelta(days=days), "days_after_start"

    numeric_date, numeric_method = _parse_numeric_date(text)
    if numeric_method is not None:
        return numeric_date, f"range_end_{numeric_method}"

    start_jy = int((_to_jalali(start) or "0").split("-", 1)[0])
    jalali_date, jalali_method = _parse_jalali_named_date(
        text,
        today,
        default_year=start_jy,
        not_before=start,
    )
    if jalali_method is not None:
        return jalali_date, f"range_end_{jalali_method}"

    english_date, english_method = _parse_english_date(text, start)
    if english_method is not None:
        return english_date, f"range_end_{english_method}"

    if "پس فردا" in text:
        return today + timedelta(days=2), "range_end_day_after_tomorrow"
    if "فردا" in text:
        return today + timedelta(days=1), "range_end_tomorrow"
    if "امروز" in text or "امشب" in text:
        return today, "range_end_today"

    days_later = re.search(
        rf"(?P<number>{_NUMBER_PATTERN})\s*روز\s*(?:دیگر|دیگه)",
        text,
    )
    if days_later:
        days = _parse_number(days_later.group("number"))
        if days is not None:
            return today + timedelta(days=days), "range_end_days_later"

    target_weekday = _find_weekday(text)
    if target_weekday is not None:
        difference = (target_weekday - start.weekday()) % 7
        return start + timedelta(days=difference or 7), "weekday_range_end"

    return _resolve_date_point(text, today, week_context)


def _resolve_shared_jalali_month_start(
    start_text: str,
    end_text: str,
    today: date,
) -> tuple[date | None, str | None]:
    """Resolve an omitted month in a Persian named-date range."""

    end_date, end_method = _parse_jalali_named_date(end_text, today)
    if end_date is None or end_method is None:
        return None, None
    day_match = re.search(rf"(?P<day>{_NUMBER_PATTERN})\s*$", start_text)
    if not day_match:
        return None, None
    start_day = _parse_number(day_match.group("day"))
    if start_day is None:
        return None, "invalid_jalali_date"
    end_jalali = _to_jalali(end_date)
    if end_jalali is None:
        return None, "invalid_jalali_date"
    year, month, _ = map(int, end_jalali.split("-"))
    try:
        start_date = _jalali_to_gregorian(year, month, start_day)
    except ValueError:
        return None, "invalid_jalali_date"
    return start_date, "shared_month_jalali_date"


def _iranian_weekday_index(value: date) -> int:
    return (value.weekday() - 5) % 7


def _time_ref(method: str | None, start: date | None) -> str | None:
    if method is None:
        return None
    start_method = method.split(":", 2)[1] if method.startswith("range:") else method
    direct = {
        "today": "today",
        "tomorrow": "tomorrow",
        "day_after_tomorrow": "day_after_tomorrow",
        "weekend": "weekend",
        "next_weekend": "next_weekend",
    }
    if start_method in direct:
        return direct[start_method]
    if start and start_method == "weekday_next_week":
        return f"day_of_next_week_{_iranian_weekday_index(start)}"
    if start and start_method in {"weekday_current_week", "next_weekday"}:
        return f"day_of_week_{_iranian_weekday_index(start)}"
    return None


class Tools:
    """Backend-owned tools with an injectable clock for deterministic tests."""

    def __init__(
        self,
        now_provider: Callable[[ZoneInfo], datetime] | None = None,
        timezone: str = TIMEZONE,
    ) -> None:
        self.timezone = timezone
        self._now_provider = now_provider or (lambda tz: datetime.now(tz))

    @staticmethod
    def looks_like_date_expression(expression: str) -> bool:
        text = normalize_persian(expression)
        if not text:
            return False
        patterns = (
            r"(?<!\d)\d{4}[/-]\d{1,2}[/-]\d{1,2}(?!\d)",
            rf"{_JALALI_DATE_PATTERN}",
            rf"(?<!\w)(?:{_ENGLISH_MONTH_PATTERN})(?!\w)",
            rf"(?<!\S)(?:{_WEEKDAY_PATTERN})(?!\S)",
            rf"{_NUMBER_PATTERN}\s*(?:شب|شبانه)",
            r"امروز|امشب|فردا|پس فردا|آخر هفته|هفته (?:بعد|بعدی|دیگه|آینده|جاری)",
        )
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)

    @staticmethod
    def asks_current_datetime(expression: str) -> bool:
        text = normalize_persian(expression)
        return bool(
            re.search(
                r"(?:امروز|الان).*(?:چند ?شنبه|چه روز|چه تاریخ|ساعت)"
                r"|ساعت.*(?:چند|چنده)"
                r"|امروز چند ?شنبه",
                text,
            )
        )

    @staticmethod
    def is_pure_current_datetime_question(expression: str) -> bool:
        text = normalize_persian(expression)
        if not Tools.asks_current_datetime(text):
            return False
        booking_cues = re.search(
            r"رزرو|اقامت|ویلا|هتل|سوئیت|سوییت|می ?خوام|می ?خواهم"
            r"|ورود|خروج|برای\s+(?:امروز|امشب|فردا|پس فردا)",
            text,
        )
        return booking_cues is None

    def get_current_datetime(self, timezone: str | None = None) -> dict:
        timezone_name = timezone or self.timezone
        tz = ZoneInfo(timezone_name)
        now = self._now_provider(tz)
        if now.tzinfo is None:
            now = now.replace(tzinfo=tz)
        else:
            now = now.astimezone(tz)

        weekday_names = [
            "دوشنبه",
            "سه‌شنبه",
            "چهارشنبه",
            "پنج‌شنبه",
            "جمعه",
            "شنبه",
            "یکشنبه",
        ]
        return {
            "datetime": now.isoformat(),
            "date": now.date().isoformat(),
            "date_gregorian": now.date().isoformat(),
            "date_jalali": _to_jalali(now.date()),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.weekday(),
            "weekday_name_fa": weekday_names[now.weekday()],
            "timezone": timezone_name,
        }

    def validate_booking_dates(
        self,
        start_date: str,
        end_date: str,
        current_date: str,
    ) -> dict:
        try:
            start = _parse_gregorian(start_date)
            end = _parse_gregorian(end_date)
            today = _parse_gregorian(current_date)
        except ValueError:
            return {
                "valid": False,
                "error_code": "invalid_date_format",
                "error": "Dates must use Gregorian YYYY-MM-DD format.",
                "message_fa": "فرمت تاریخ معتبر نیست.",
            }

        if start < today:
            return {
                "valid": False,
                "error_code": "start_date_in_past",
                "error": "Start date cannot be in the past.",
                "message_fa": "تاریخ ورود نمی‌تواند در گذشته باشد.",
            }
        if end <= start:
            return {
                "valid": False,
                "error_code": "end_not_after_start",
                "error": "End date must be after start date.",
                "message_fa": "تاریخ خروج باید بعد از تاریخ ورود باشد.",
            }
        return {
            "valid": True,
            "nights": (end - start).days,
            "error_code": None,
            "error": None,
            "message_fa": None,
        }

    @staticmethod
    def validate_guest_count(count: int) -> dict:
        if isinstance(count, bool) or not isinstance(count, int):
            return {
                "valid": False,
                "error_code": "guest_count_not_integer",
                "error": "Guest count must be an integer.",
                "message_fa": "تعداد مهمان باید عدد صحیح باشد.",
            }
        if not 1 <= count <= MAX_GUESTS:
            return {
                "valid": False,
                "error_code": "guest_count_out_of_range",
                "error": f"Guest count must be between 1 and {MAX_GUESTS}.",
                "message_fa": f"تعداد مهمان باید بین ۱ تا {MAX_GUESTS} نفر باشد.",
            }
        return {
            "valid": True,
            "error_code": None,
            "error": None,
            "message_fa": None,
        }

    def resolve_date_intent(
        self,
        date_intent: dict,
        known_start_date: str | None = None,
        known_duration: int | None = None,
        reference_date: str | None = None,
    ) -> dict:
        """Resolve LLM-understood date semantics using the backend clock.

        The input contains meaning, not converted dates. For example, the LLM
        can emit two Jalali points and mark the checkout month as inherited.
        This function converts those points and rejects a reversed range
        without trying to repair it.
        """

        raw_text = ""
        if isinstance(date_intent, dict):
            raw_text = str(date_intent.get("raw_text") or "").strip()
        if not isinstance(date_intent, dict):
            return self._intent_error("invalid_date_intent", raw_text)

        current = self.get_current_datetime(self.timezone)
        if reference_date is not None:
            try:
                today = _parse_gregorian(reference_date)
            except ValueError:
                return self._intent_error("invalid_reference_date", raw_text)
            current["date"] = today.isoformat()
            current["date_gregorian"] = today.isoformat()
            current["date_jalali"] = _to_jalali(today)
        else:
            today = _parse_gregorian(current["date"])

        known_start: date | None = None
        if known_start_date:
            try:
                known_start = _parse_gregorian(known_start_date)
            except ValueError:
                return self._intent_error("invalid_known_start_date", raw_text)

        if known_duration is not None and (
            isinstance(known_duration, bool)
            or not isinstance(known_duration, int)
            or known_duration < 1
        ):
            return self._intent_error("invalid_known_duration", raw_text)

        duration = date_intent.get("duration_nights")
        if duration is not None and (
            isinstance(duration, bool)
            or not isinstance(duration, int)
            or duration < 1
        ):
            return self._intent_error("invalid_duration", raw_text)

        start_point = date_intent.get("start")
        end_point = date_intent.get("end")
        if start_point is not None and not isinstance(start_point, dict):
            return self._intent_error("invalid_start_intent", raw_text)
        if end_point is not None and not isinstance(end_point, dict):
            return self._intent_error("invalid_end_intent", raw_text)
        semantic_label = date_intent.get("semantic_label")
        # Weekend labels are a backend-owned business definition.  Treat them
        # as authoritative even if the LLM redundantly emits relative start/end
        # points. Otherwise a live model can reduce a next-weekend request to
        # "+7 days" (for example Saturday-to-Monday), despite correctly setting
        # semantic_label="next_weekend".
        weekend_semantic = semantic_label in {"weekend", "next_weekend"}
        if (
            start_point is None
            and end_point is None
            and duration is None
            and not weekend_semantic
        ):
            return self._intent_error("empty_date_intent", raw_text)

        start: date | None = None
        end: date | None = None
        start_method: str | None = None
        end_method: str | None = None

        if weekend_semantic:
            # Iranian weekend days are Thursday and Friday. A booking covering
            # both days checks in on Thursday and checks out on Saturday.
            days_until_thursday = (3 - today.weekday()) % 7
            start = today + timedelta(days=days_until_thursday)
            if semantic_label == "next_weekend":
                start += timedelta(days=7)
            end = start + timedelta(days=2)
            start_method = semantic_label
            end_method = "weekend_checkout_saturday"
        elif start_point is not None:
            start, start_method = self._resolve_intent_point(
                start_point,
                today=today,
                start=None,
                is_end=False,
            )
            if start is None:
                return self._intent_error(start_method or "invalid_start_intent", raw_text)
        elif known_start is not None:
            start = known_start
            start_method = "known_start"
        elif end_point is not None:
            return self._intent_error("end_without_start", raw_text)
        elif duration is not None:
            return self._partial_duration(duration, current, raw_text)

        if not weekend_semantic and end_point is not None:
            end, end_method = self._resolve_intent_point(
                end_point,
                today=today,
                start=start,
                is_end=True,
            )
            if end is None:
                return self._intent_error(end_method or "invalid_end_intent", raw_text)

        effective_duration = duration
        if end is None and effective_duration is None and start_point is not None:
            effective_duration = known_duration

        if end is None and effective_duration is not None and start is not None:
            end = start + timedelta(days=effective_duration)
            end_method = "duration"

        nights: int | None = effective_duration
        if start is not None and end is not None:
            validation = self.validate_booking_dates(
                start.isoformat(),
                end.isoformat(),
                today.isoformat(),
            )
            if not validation["valid"]:
                return {**validation, "original_expression": raw_text}
            range_nights = validation["nights"]
            if duration is not None and duration != range_nights:
                return {
                    "valid": False,
                    "error_code": "duration_range_conflict",
                    "error": "The stated duration conflicts with the date range.",
                    "message_fa": (
                        f"این بازه {range_nights} شب است، اما در درخواست "
                        f"{duration} شب گفته شده است."
                    ),
                    "range_nights": range_nights,
                    "supplied_nights": duration,
                    "original_expression": raw_text,
                }
            nights = range_nights
        elif start is not None and start < today:
            return self._intent_error("start_date_in_past", raw_text)

        time_ref = self._intent_time_ref(
            date_intent.get("semantic_label"),
            start_point,
            start,
        )
        return {
            "valid": True,
            "start_date": start.isoformat() if start else None,
            "end_date": end.isoformat() if end else None,
            "start_date_gregorian": start.isoformat() if start else None,
            "end_date_gregorian": end.isoformat() if end else None,
            "start_date_jalali": _to_jalali(start),
            "end_date_jalali": _to_jalali(end),
            "nights": nights,
            "duration": nights,
            "time_ref": time_ref,
            "needs_start_date": start is None,
            "needs_duration": end is None,
            "resolved_by": f"intent:{start_method}:{end_method}",
            "reference_date": current["date"],
            "reference_date_jalali": current["date_jalali"],
            "reference_datetime": current["datetime"],
            "timezone": current["timezone"],
            "original_expression": raw_text,
            "error_code": None,
            "error": None,
            "message_fa": None,
        }

    def _resolve_intent_point(
        self,
        point: dict,
        *,
        today: date,
        start: date | None,
        is_end: bool,
    ) -> tuple[date | None, str | None]:
        kind = point.get("kind")
        if kind == "relative":
            days = point.get("relative_days")
            if isinstance(days, bool) or not isinstance(days, int) or days < 0:
                return None, "invalid_relative_date"
            relative_to = point.get("relative_to")
            if relative_to == "start":
                if start is None:
                    return None, "relative_end_without_start"
                return start + timedelta(days=days), "relative_to_start"
            if relative_to not in {"today", None}:
                return None, "invalid_relative_base"
            return today + timedelta(days=days), "relative_to_today"

        if kind == "weekday":
            weekday_name = point.get("weekday")
            if weekday_name not in _INTENT_WEEKDAYS:
                return None, "invalid_weekday"
            target = _INTENT_WEEKDAYS[weekday_name]
            scope = point.get("week_scope")
            if scope not in {"current", "next", "nearest"}:
                return None, "invalid_week_scope"

            if is_end and start is not None and scope == "nearest":
                difference = (target - start.weekday()) % 7
                return start + timedelta(days=difference or 7), "weekday_after_start"

            week_start = _iranian_week_start(today)
            iranian_offset = (target - 5) % 7
            if scope == "current":
                return week_start + timedelta(days=iranian_offset), "weekday_current_week"
            if scope == "next":
                return (
                    week_start + timedelta(days=7 + iranian_offset),
                    "weekday_next_week",
                )
            difference = (target - today.weekday()) % 7
            return today + timedelta(days=difference or 7), "nearest_weekday"

        if kind != "absolute":
            return None, "invalid_date_point_kind"

        calendar_name = point.get("calendar")
        if calendar_name not in {"jalali", "gregorian"}:
            return None, "invalid_calendar"

        day = point.get("day")
        month = point.get("month")
        year = point.get("year")
        if isinstance(day, bool) or not isinstance(day, int):
            return None, f"invalid_{calendar_name}_date"
        if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
            return None, f"invalid_{calendar_name}_date"

        inherited_month = bool(point.get("month_inherited_from_start"))
        if month is None and inherited_month:
            if start is None:
                return None, "inherited_month_without_start"
            if calendar_name == "jalali":
                start_parts = (_to_jalali(start) or "").split("-")
                year = year or int(start_parts[0])
                month = int(start_parts[1])
            else:
                year = year or start.year
                month = start.month
        if isinstance(month, bool) or not isinstance(month, int):
            return None, f"invalid_{calendar_name}_date"

        try:
            if calendar_name == "jalali":
                current_year = int((_to_jalali(today) or "0").split("-", 1)[0])
                if year is None and is_end and start is not None:
                    current_year = int((_to_jalali(start) or "0").split("-", 1)[0])
                resolved_year = year or current_year
                result = _jalali_to_gregorian(resolved_year, month, day)

                if year is None and not is_end and result < today:
                    result = _jalali_to_gregorian(resolved_year + 1, month, day)
                elif year is None and is_end and start is not None and result <= start:
                    start_year, start_month, _ = map(
                        int,
                        (_to_jalali(start) or "0-0-0").split("-"),
                    )
                    # Only an explicit calendar wrap (e.g. Esfand to Farvardin)
                    # advances the year. Same/inherited month ranges stay in
                    # order and are rejected by validate_booking_dates.
                    if not inherited_month and month < start_month:
                        result = _jalali_to_gregorian(start_year + 1, month, day)
                return result, "absolute_jalali"

            current_year = today.year
            if year is None and is_end and start is not None:
                current_year = start.year
            resolved_year = year or current_year
            result = date(resolved_year, month, day)
            if year is None and not is_end and result < today:
                result = date(resolved_year + 1, month, day)
            elif year is None and is_end and start is not None and result <= start:
                if not inherited_month and month < start.month:
                    result = date(start.year + 1, month, day)
            return result, "absolute_gregorian"
        except (TypeError, ValueError):
            return None, f"invalid_{calendar_name}_date"

    @staticmethod
    def _intent_time_ref(
        semantic_label: str | None,
        start_point: dict | None,
        start: date | None,
    ) -> str | None:
        direct = {
            "today": "today",
            "tomorrow": "tomorrow",
            "day_after_tomorrow": "day_after_tomorrow",
            "weekend": "weekend",
            "next_weekend": "next_weekend",
            "midweek": "midweek",
            "end_of_month": "end_of_month",
            "next_end_of_month": "next_end_of_month",
        }
        if semantic_label in direct:
            return direct[semantic_label]
        if not isinstance(start_point, dict) or start is None:
            return None
        if start_point.get("kind") == "relative":
            return {0: "today", 1: "tomorrow", 2: "day_after_tomorrow"}.get(
                start_point.get("relative_days")
            )
        if start_point.get("kind") == "weekday":
            index = _iranian_weekday_index(start)
            if start_point.get("week_scope") == "next":
                return f"day_of_next_week_{index}"
            return f"day_of_week_{index}"
        return None

    @staticmethod
    def _intent_error(code: str, expression: str) -> dict:
        messages = {
            "invalid_date_intent": "ساختار تاریخ معتبر نیست.",
            "empty_date_intent": "عبارت تاریخ کامل نیست.",
            "invalid_reference_date": "تاریخ مرجع معتبر نیست.",
            "invalid_known_start_date": "تاریخ ورود ذخیره‌شده معتبر نیست.",
            "invalid_known_duration": "مدت اقامت ذخیره‌شده معتبر نیست.",
            "invalid_duration": "مدت اقامت باید حداقل یک شب باشد.",
            "invalid_start_intent": "تاریخ ورود قابل تبدیل نیست.",
            "invalid_end_intent": "تاریخ خروج قابل تبدیل نیست.",
            "end_without_start": "ابتدا تاریخ ورود را بفرمایید.",
            "invalid_relative_date": "عبارت تاریخ نسبی معتبر نیست.",
            "relative_end_without_start": "برای محاسبه تاریخ خروج، تاریخ ورود لازم است.",
            "invalid_relative_base": "مبنای تاریخ نسبی معتبر نیست.",
            "invalid_weekday": "روز هفته قابل تشخیص نیست.",
            "invalid_week_scope": "بازهٔ هفته قابل تشخیص نیست.",
            "invalid_date_point_kind": "نوع عبارت تاریخ معتبر نیست.",
            "invalid_calendar": "تقویم تاریخ مشخص نیست.",
            "invalid_jalali_date": "تاریخ شمسی واردشده معتبر نیست.",
            "invalid_gregorian_date": "تاریخ میلادی واردشده معتبر نیست.",
            "inherited_month_without_start": "برای تشخیص ماه خروج، تاریخ ورود لازم است.",
            "start_date_in_past": "تاریخ ورود نمی‌تواند در گذشته باشد.",
        }
        return {
            "valid": False,
            "error_code": code,
            "error": code,
            "message_fa": messages.get(code, "تاریخ از درخواست قابل تشخیص نبود."),
            "original_expression": expression,
        }

    def resolve_date_expression(
        self,
        expression: str,
        known_start_date: str | None = None,
        known_duration: int | None = None,
        expecting_end: bool = False,
        reference_date: str | None = None,
    ) -> dict:
        current = self.get_current_datetime(self.timezone)
        if reference_date is not None:
            try:
                today = _parse_gregorian(reference_date)
            except ValueError:
                return self._error("invalid_reference_date", expression)
            current["date"] = today.isoformat()
            current["date_gregorian"] = today.isoformat()
            current["date_jalali"] = _to_jalali(today)
        else:
            today = _parse_gregorian(current["date"])

        text = normalize_persian(expression)
        if not text:
            return self._error("empty_expression", expression)

        duration_match = re.search(
            rf"(?:(?:به\s+مدت|برای)\s*)?"
            rf"(?P<number>{_NUMBER_PATTERN})\s*(?:شب|شبانه)",
            text,
        )
        supplied_nights: int | None = None
        date_text = text
        if duration_match:
            supplied_nights = _parse_number(duration_match.group("number"))
            if supplied_nights is None or supplied_nights < 1:
                return self._error("invalid_duration", expression)
            date_text = normalize_persian(
                text[: duration_match.start()] + " " + text[duration_match.end() :]
            )

        known_start: date | None = None
        if known_start_date:
            try:
                known_start = _parse_gregorian(known_start_date)
            except ValueError:
                return self._error("invalid_known_start_date", expression)
        if known_duration is not None and (
            isinstance(known_duration, bool)
            or not isinstance(known_duration, int)
            or known_duration < 1
        ):
            return self._error("invalid_known_duration", expression)

        context = _week_context(date_text)
        start: date | None = None
        end: date | None = None
        resolved_by: str | None = None

        # Try every Persian range-connector split from right to left. This
        # avoids mistaking a price range for the date range when both appear
        # in the same message.
        range_result = None
        split_positions = [match.start() for match in re.finditer(r"\s+تا\s+", date_text)]
        for position in reversed(split_positions):
            connector = re.search(r"\s+تا\s+", date_text[position:])
            if connector is None:
                continue
            split_end = position + connector.end()
            start_text = date_text[:position].strip()
            end_text = date_text[split_end:].strip()
            candidate_start, start_method = _resolve_date_point(
                start_text,
                today,
                context,
            )
            if candidate_start is None:
                candidate_start, start_method = _resolve_shared_jalali_month_start(
                    start_text,
                    end_text,
                    today,
                )
                if candidate_start is None:
                    continue
            candidate_end, end_method = _resolve_range_end(
                end_text,
                today,
                candidate_start,
                context,
            )
            if candidate_end is None:
                continue
            range_result = (
                candidate_start,
                candidate_end,
                f"range:{start_method}:{end_method}",
            )
            break

        if range_result is not None:
            start, end, resolved_by = range_result
            validation = self.validate_booking_dates(
                start.isoformat(),
                end.isoformat(),
                today.isoformat(),
            )
            if not validation["valid"]:
                return {
                    **validation,
                    "original_expression": expression,
                }
            range_nights = validation["nights"]
            if supplied_nights is not None and supplied_nights != range_nights:
                return {
                    "valid": False,
                    "error_code": "duration_range_conflict",
                    "error": "The stated duration conflicts with the date range.",
                    "message_fa": (
                        f"این بازه {range_nights} شب است، اما در متن "
                        f"{supplied_nights} شب گفته شده است."
                    ),
                    "range_nights": range_nights,
                    "supplied_nights": supplied_nights,
                    "original_expression": expression,
                }
            nights = range_nights
        elif expecting_end and known_start and supplied_nights is None:
            end, end_method = _resolve_range_end(
                date_text,
                today,
                known_start,
                context,
            )
            if end is None:
                return self._error(end_method or "unresolved_end_date", expression)
            start = known_start
            resolved_by = f"known_start_to:{end_method}"
            validation = self.validate_booking_dates(
                start.isoformat(),
                end.isoformat(),
                today.isoformat(),
            )
            if not validation["valid"]:
                return {**validation, "original_expression": expression}
            nights = validation["nights"]
        else:
            start, resolved_by = _resolve_date_point(date_text, today, context)
            nights = supplied_nights

            if start is None and supplied_nights is not None and known_start:
                start = known_start
                resolved_by = "known_start_with_duration"

            if start is None and supplied_nights is not None:
                return self._partial_duration(supplied_nights, current, expression)

            if start is None:
                return self._error(resolved_by or "unresolved_date", expression)

            effective_duration = supplied_nights
            if effective_duration is None and known_duration is not None:
                effective_duration = known_duration
                resolved_by = f"{resolved_by}:known_duration"

            if effective_duration is not None:
                nights = effective_duration
                end = start + timedelta(days=effective_duration)
                validation = self.validate_booking_dates(
                    start.isoformat(),
                    end.isoformat(),
                    today.isoformat(),
                )
                if not validation["valid"]:
                    return {**validation, "original_expression": expression}
            elif start < today:
                return self._error("start_date_in_past", expression)

        return {
            "valid": True,
            "start_date": start.isoformat(),
            "end_date": end.isoformat() if end else None,
            "start_date_gregorian": start.isoformat(),
            "end_date_gregorian": end.isoformat() if end else None,
            "start_date_jalali": _to_jalali(start),
            "end_date_jalali": _to_jalali(end),
            "nights": nights,
            "duration": nights,
            "time_ref": _time_ref(resolved_by, start),
            "needs_start_date": False,
            "needs_duration": end is None,
            "resolved_by": resolved_by,
            "reference_date": current["date"],
            "reference_date_jalali": current["date_jalali"],
            "reference_datetime": current["datetime"],
            "timezone": current["timezone"],
            "original_expression": expression,
            "error_code": None,
            "error": None,
            "message_fa": None,
        }

    @staticmethod
    def _partial_duration(nights: int, current: dict, expression: str) -> dict:
        return {
            "valid": True,
            "start_date": None,
            "end_date": None,
            "start_date_gregorian": None,
            "end_date_gregorian": None,
            "start_date_jalali": None,
            "end_date_jalali": None,
            "nights": nights,
            "duration": nights,
            "time_ref": None,
            "needs_start_date": True,
            "needs_duration": False,
            "resolved_by": "duration_only",
            "reference_date": current["date"],
            "reference_date_jalali": current["date_jalali"],
            "reference_datetime": current["datetime"],
            "timezone": current["timezone"],
            "original_expression": expression,
            "error_code": None,
            "error": None,
            "message_fa": None,
        }

    @staticmethod
    def _error(code: str, expression: str) -> dict:
        messages = {
            "empty_expression": "عبارت تاریخ خالی است.",
            "invalid_duration": "مدت اقامت باید حداقل یک شب باشد.",
            "invalid_reference_date": "تاریخ مرجع معتبر نیست.",
            "invalid_known_start_date": "تاریخ ورود ذخیره‌شده معتبر نیست.",
            "invalid_known_duration": "مدت اقامت ذخیره‌شده معتبر نیست.",
            "invalid_jalali_date": "تاریخ شمسی واردشده معتبر نیست.",
            "invalid_gregorian_date": "تاریخ میلادی واردشده معتبر نیست.",
            "start_date_in_past": "تاریخ ورود نمی‌تواند در گذشته باشد.",
            "unresolved_end_date": "تاریخ خروج قابل تشخیص نبود.",
            "unresolved_date": "تاریخ از متن قابل تشخیص نبود.",
        }
        message_fa = messages.get(code, "تاریخ از متن قابل تشخیص نبود.")
        return {
            "valid": False,
            "error_code": code,
            "error": code,
            "message_fa": message_fa,
            "original_expression": expression,
        }


__all__ = ["Tools", "infer_persian_weekday", "normalize_persian"]
