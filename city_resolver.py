import re
import unicodedata
from functools import lru_cache

import requests

from config import CITY_SOURCE_URL, PUBLIC_BASE_URL


def _city_source_url() -> str:
    if CITY_SOURCE_URL:
        return CITY_SOURCE_URL
    if PUBLIC_BASE_URL:
        return f"{PUBLIC_BASE_URL}/HbSearch/HbSearchUV/Home/GetVars"
    raise RuntimeError(
        "MIHMANSHO_CITY_SOURCE_URL or MIHMANSHO_PUBLIC_BASE_URL must be configured."
    )


def _normalize_city_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)

    value = value.translate(
        str.maketrans({
            "ي": "ی",
            "ى": "ی",
            "ك": "ک",
        })
    )

    # Treat joined and space-separated city spellings as equivalent.
    return re.sub(
        r"[\s\u200c\-–—_().،,]+",
        "",
        value,
    ).casefold()


@lru_cache(maxsize=1)
def get_mihmansho_cities() -> tuple[dict, ...]:
    response = requests.post(
        _city_source_url(),
        headers={
            "User-Agent": "Mozilla/5.0",
            "X-Requested-With": "XMLHttpRequest",
        },
        data={},
        timeout=20,
    )

    response.raise_for_status()

    data = response.json()
    cities = data.get("CitiesHome")

    if not isinstance(cities, list):
        raise RuntimeError(
            "فهرست شهرهای مهمان‌شو دریافت نشد."
        )

    return tuple(cities)


def resolve_mihmansho_city(city_name: str) -> dict:
    target = _normalize_city_name(city_name)

    for city in get_mihmansho_cities():
        aliases = [city["CityName"]]

        # Include alternate names returned by the source service.
        keys = city.get("Keys") or ""
        aliases.extend(
            re.split(r"[,،|/]", keys)
        )

        if any(
            alias
            and _normalize_city_name(alias) == target
            for alias in aliases
        ):
            state_slug = city["StateLatinName"]
            city_slug = city["CityLatinName"]

            return {
                "city_id": city["CityId"],
                "city_name": city["CityName"],
                "state_name": city["StateName"],
                "state_slug": state_slug,
                "city_slug": city_slug,
                "search_path": (
                    f"/property/{state_slug}/{city_slug}"
                ),
                "listing_count": city.get("CountHome"),
            }

    raise ValueError(
        f"شهر «{city_name}» در مهمان‌شو پیدا نشد."
    )
