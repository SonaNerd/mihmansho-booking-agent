from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
PERSIAN = re.compile(r"[\u0600-\u06FF]")
URL_LITERAL = re.compile(r"(?:https?|wss?|ftp)://[A-Za-z0-9]")
IPV4_LITERAL = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d)"
)
PROVIDER_SECRET = re.compile(
    r"(?:AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,})"
)


def _python_files() -> list[Path]:
    return sorted(
        path
        for path in PROJECT_DIR.rglob("*.py")
        if not any(part.startswith(".") for part in path.relative_to(PROJECT_DIR).parts)
    )


def test_python_comments_and_docstrings_are_english_only():
    violations: list[str] = []

    for path in _python_files():
        relative = path.relative_to(PROJECT_DIR)
        source = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT and PERSIAN.search(token.string):
                violations.append(f"{relative}:{token.start[0]} comment")

        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                docstring = ast.get_docstring(node, clean=False)
                if docstring and PERSIAN.search(docstring):
                    line = getattr(node.body[0], "lineno", 1)
                    violations.append(f"{relative}:{line} docstring")

    assert not violations, "Persian technical comments found: " + ", ".join(violations)


def test_repository_has_no_hardcoded_network_addresses_or_provider_secrets():
    violations: list[str] = []
    text_suffixes = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml"}

    for path in sorted(PROJECT_DIR.rglob("*")):
        relative = path.relative_to(PROJECT_DIR)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts[:-1]):
            continue
        if path.name != ".env.example" and path.suffix not in text_suffixes:
            continue

        text = path.read_text(encoding="utf-8")
        if URL_LITERAL.search(text):
            violations.append(f"{relative}: URL")
        if IPV4_LITERAL.search(text):
            violations.append(f"{relative}: IPv4")
        if PROVIDER_SECRET.search(text):
            violations.append(f"{relative}: provider secret")

    assert not violations, "Repository hygiene violations: " + ", ".join(violations)


def test_example_environment_contains_no_secret_values():
    sensitive_name = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)", re.IGNORECASE)
    violations: list[str] = []

    for line_number, raw_line in enumerate(
        (PROJECT_DIR / ".env.example").read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if sensitive_name.search(name) and value.strip():
            violations.append(f".env.example:{line_number}")

    assert not violations, "Secret-like example values found: " + ", ".join(violations)
