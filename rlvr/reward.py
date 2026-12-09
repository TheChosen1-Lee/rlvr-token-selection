import re
from decimal import Decimal


ANSWER_LINE = re.compile(r"(?m)^[ \t]*####([^\r\n]*)")
NEXT_QUESTION = re.compile(r"(?m)^[ \t]*Question:")
NUMBER = re.compile(
    r"[ \t]*(?P<prefix>[+-]?[\$£€]?|[\$£€][+-]?)[ \t]*"
    r"(?P<number>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)[ \t]*"
)


def parse_number(text):
    match = NUMBER.fullmatch(text.replace("−", "-"))
    if not match:
        return None
    sign = "-" if "-" in match["prefix"] else ""
    return Decimal(sign + match["number"].replace(",", ""))


def parse_answer(generation):
    scoring_text = NEXT_QUESTION.split(generation, maxsplit=1)[0]
    candidates = ANSWER_LINE.findall(scoring_text)
    return parse_number(candidates[-1]) if candidates else None


def reference_answer(annotation):
    # Some dataset annotations put the final marker after prose on the same line.
    _, marker, tail = annotation.rpartition("####")
    value = parse_number(tail.strip()) if marker else None
    if value is None:
        raise ValueError(f"Invalid dataset answer marker: {annotation!r}")
    return str(value)


def verify(generation, expected):
    parsed = parse_answer(generation)
    return int(parsed == Decimal(expected)), parsed is not None
