"""Python port of the vendored 8R judge with constants read from its JS source."""

import ast
import json
import re
from pathlib import Path
from typing import TypedDict


_VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "8r"
_SOURCE = (_VENDOR / "judge.cjs").read_text(encoding="utf-8")
_JS_STRING = r'''"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*' '''.strip()


def _strings(name: str) -> list[str]:
    # A semicolon inside a quoted literal is part of the value, including in PUNCT.
    pattern = rf"\bconst\s+{name}\s*=\s*((?:{_JS_STRING}|[^;\"'])+);"
    match = re.search(pattern, _SOURCE)
    if match is None:
        raise ValueError(f"Could not read {name} from the vendored 8R judge")
    return [ast.literal_eval(literal) for literal in re.findall(_JS_STRING, match[1])]


_PUNCT = "".join(_strings("PUNCT"))
PUNCT_CHARS = frozenset(_PUNCT)
NEUTRAL_DIGITS = frozenset("".join(_strings("NEUTRAL_DIGITS")))
SPECIAL_LOW_TOKENS = frozenset(_strings("SPECIAL_LOW_TOKENS"))
UNIVERSE_CHARS = frozenset("".join(_strings("UNIVERSE")))
D_CHARS = frozenset("".join(_strings("D")))
E_CHARS = frozenset("".join(_strings("E")))
ALLOWED_CHARS = UNIVERSE_CHARS | NEUTRAL_DIGITS | D_CHARS | E_CHARS | PUNCT_CHARS
_KINDS = dict.fromkeys(D_CHARS, "D") | dict.fromkeys(E_CHARS, "E")


class Judgment(TypedDict):
    valid: bool
    should_e: bool
    throne: str | None
    set: str | None
    start: int | None
    end: int | None
    position: int | None
    reason: str
    body: str


def normalize(text: str) -> str:
    return text.rstrip(_PUNCT)


def _result(
    reason: str, body: str, throne: str | None = None, kind: str | None = None,
    start: int | None = None, end: int | None = None,
) -> Judgment:
    return Judgment(
        valid=reason != "invalid", should_e=kind == "D", throne=throne, set=kind,
        start=start, end=end, position=start, reason=reason, body=body,
    )


def judge(text: str) -> Judgment:
    if not isinstance(text, str):
        raise TypeError("judge() 只接受字符串")
    if not ALLOWED_CHARS.issuperset(text):
        return _result("invalid", text)
    body = normalize(text)
    if not body:
        return _result("empty", body)
    for index in range(len(body) - 1, -1, -1):
        char = body[index]
        kind = _KINDS.get(char)
        if kind is None:
            continue
        # All allowed characters are BMP, so these are also JS UTF-16 offsets.
        token = body[index - 1 : index + 1] if index else ""
        if token in SPECIAL_LOW_TOKENS:
            return _result("E_SPECIAL", body, token, "E_SPECIAL", index - 1, index)
        return _result(kind, body, char, kind, index, index)
    return _result("none", body)


def load_golden_cases() -> list[dict]:
    return json.loads((_VENDOR / "8r_strict_cases.json").read_text(encoding="utf-8"))["cases"]
