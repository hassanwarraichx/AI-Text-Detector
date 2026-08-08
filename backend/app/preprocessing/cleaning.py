import re

_SPACES_RE = re.compile(r"[ \t]+")
_NEWLINE_SPACES_RE = re.compile(r"[ \t]*\n[ \t]*")


def clean_text(text: str) -> str:
    """Normalize whitespace and line endings while preserving sentence structure.

    - Unifies line endings to ``\\n`` (``\\r\\n`` and ``\\r`` become ``\\n``).
    - Collapses runs of spaces/tabs within a line to a single space.
    - Removes spaces/tabs immediately around newlines but keeps blank lines.
    - Trims leading/trailing whitespace.

    Deliberately does NOT strip punctuation and does NOT lowercase. Case and
    punctuation patterns are intended detection signals in later phases (e.g.
    AI-generated text tends to have unusually uniform punctuation and casing),
    so "simplifying" them away would destroy information. Do not remove the
    newline/blank-line preservation either: paragraph structure is part of the
    text's structure and would be lost if lines were merged into spaces.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _SPACES_RE.sub(" ", normalized)
    normalized = _NEWLINE_SPACES_RE.sub("\n", normalized)
    return normalized.strip()
