# Mihmansho Booking Assistant v5.4

A stateful, Persian-language booking assistant with grounded FAQ responses,
structured intent extraction, date resolution, listing search, and optional
Open WebUI integration.

## Highlights

- Maintains booking state across multiple user messages.
- Extracts booking details through strict structured outputs.
- Resolves Persian relative dates, weekdays, Jalali dates, and date ranges.
- Validates guest counts, required fields, and booking dates in the backend.
- Answers policy and reservation FAQs only from `rules.txt`.
- Keeps pure FAQ requests from changing the current booking state.
- Crawls configured search-result pages and returns structured listings.
- Exposes both a FastAPI service and an interactive CLI.
- Includes an Open WebUI pipe for connecting the chat interface to the API.

## FAQ Behavior

- A policy-only question uses `conversation_kind=faq` and
  `faq_topic=rules`.
- A question about reservation methods, payment, or booking options uses
  `conversation_kind=faq` and `faq_topic=reservation_options`.
- A message containing both an FAQ and booking details keeps
  `conversation_kind=booking_update` while retaining the detected
  `faq_topic`.
- A pure FAQ never updates or clears booking fields.
- FAQ answers are generated only from `rules.txt`. If the document does not
  support an answer, the assistant returns a fixed not-found response.
- After answering an FAQ, the assistant continues the booking flow when
  required information is still missing.

## Processing Flow

1. `OpenAIBookingInterpreter` classifies the message, extracts booking fields,
   and identifies any FAQ topic through structured output.
2. The backend validates the interpretation and changes state only for a
   booking update.
3. When an FAQ topic is present, `OpenAIFAQResponder` receives the user
   question and the complete rules document.
4. The FAQ responder returns a grounded answer, support status, and matching
   source-section names through structured output.
5. The final reply combines the FAQ answer with the next appropriate booking
   prompt when needed.

## Project Structure

| Path | Purpose |
| --- | --- |
| `main.py` | FastAPI application and interactive CLI |
| `agents.py` | Booking state, orchestration, interpretation, and FAQ logic |
| `tools.py` | Validation and Persian date-resolution utilities |
| `mihmansho_crawler.py` | Search-result crawler and listing parser |
| `city_resolver.py` | City lookup and normalization |
| `config.py` | Environment-based runtime configuration |
| `openwebui_pipe.py` | Open WebUI integration pipe |
| `rules.txt` | Grounding document for FAQ responses |
| `mihmanshow_clean.json` | Booking-form schema |
| `tests/` | Functional and repository-hygiene tests |

## Requirements

- Python 3.10 or newer
- An OpenAI-compatible API key
- Access to the configured public site and city data source when search is
  enabled

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure the required values in `.env` before starting the application.

| Variable | Description |
| --- | --- |
| `OPENAI_API_KEY` | API credential; required for live model calls |
| `OPENAI_MODEL` | Model used for interpretation and grounded FAQ responses |
| `OPENAI_BASE_URL` | Optional compatible API endpoint |
| `MIHMANSHO_PUBLIC_BASE_URL` | Public base endpoint used to build search links |
| `MIHMANSHO_ALLOWED_HOSTS` | Comma-separated host allowlist for crawler validation |
| `MIHMANSHO_CITY_SOURCE_URL` | Optional explicit city-data endpoint |
| `MIHMANSHO_TIMEZONE` | Runtime timezone |
| `MIHMANSHO_MAX_GUESTS` | Maximum accepted guest count |
| `MIHMANSHO_HOST` | Host interface used by the FastAPI server |
| `MIHMANSHO_PORT` | Port used by the FastAPI server |
| `MIHMANSHO_DEBUG_TOOLS` | Enables tool-call debug logging when set to a true value |
| `MIHMANSHO_FORM_SCHEMA` | Optional custom path to the booking-form schema |
| `MIHMANSHO_RULES_PATH` | Optional custom path to the FAQ grounding document |

## Running the Application

Start the API:

```bash
python main.py
```

Start the interactive CLI:

```bash
python main.py --cli
```

For Open WebUI, install `openwebui_pipe.py` as a pipe and configure its
`API_URL` valve with the deployed chat endpoint.

## API Response Example

```json
{
  "session_id": "example-session",
  "reply": "A grounded Persian response is returned here.",
  "complete": false,
  "payload": null,
  "state": {},
  "intent": "faq",
  "faq_topic": "rules",
  "faq_answered": true,
  "faq_sources": ["Matched rules section"]
}
```

`faq_sources` is intended for logging, debugging, and grounding verification.
It does not need to be displayed to end users.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The test suite covers:

- state preservation for pure FAQ messages;
- mixed FAQ and booking updates;
- reservation-option questions;
- FAQ handling after a booking is complete;
- unsupported questions;
- FAQ service failures;
- metadata reset behavior; and
- repository checks for Persian technical comments, hardcoded network
  addresses, and common provider-secret patterns.

## Security

- API credentials are loaded from environment variables and are not stored in
  the source code.
- `.env` files are excluded from Git, while `.env.example` contains only blank
  credential and endpoint fields.
- Runtime network endpoints are supplied through environment variables or the
  Open WebUI valve configuration.
- Crawler requests are restricted to explicitly configured hosts.
- The repository-hygiene tests prevent common credentials and hardcoded
  network addresses from being committed accidentally.
