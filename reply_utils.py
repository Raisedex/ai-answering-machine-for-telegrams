import re


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_REASONING_HEADER_RE = re.compile(
    r"^\s*(?:thinking process|thought process|chain of thought|reasoning|analysis)\s*:\s*",
    re.IGNORECASE,
)
_REASONING_STEP_RE = re.compile(
    r"(?im)^\s*\d+\.\s*(?:analyze|determine|draft|select|self-correction|final polish|final answer|analysis|reasoning)"
)
_FINAL_MARKER_RE = re.compile(
    r"(?is)(?:^|\n)\s*(?:\d+\.\s*)?(?:final(?: answer| response| polish)?|reply|response|answer|итог|финальный ответ|ответ)\s*:\s*(.*)$"
)
_QUOTED_CANDIDATE_RE = re.compile(r"[\"“«]([^\"”»\n]{2,500})[\"”»]?", re.IGNORECASE)


def _clean_block(text: str) -> str:
    text = text.replace("\r\n", "\n").strip()
    return _EXCESS_NEWLINES_RE.sub("\n\n", text)


def _strip_wrapping_quotes(text: str) -> str:
    text = text.strip()
    if text[:1] in {'"', "'", "“", "«"}:
        text = text[1:].lstrip()
    if text[-1:] in {'"', "'", "”", "»"}:
        text = text[:-1].rstrip()
    return text.strip()


def _extract_last_quoted_candidate(text: str) -> str:
    matches = [match.group(1).strip() for match in _QUOTED_CANDIDATE_RE.finditer(text)]
    if not matches:
        return ""
    return matches[-1]


def _split_plain_reasoning(text: str) -> tuple[list[str], str]:
    cleaned = _clean_block(text)
    if not cleaned:
        return [], ""

    looks_like_reasoning = bool(
        _REASONING_HEADER_RE.match(cleaned)
        or (
            cleaned.lower().startswith("thinking process")
            and "\n1." in cleaned
        )
        or _REASONING_STEP_RE.search(cleaned)
    )
    if not looks_like_reasoning:
        return [], cleaned

    final_match = _FINAL_MARKER_RE.search(cleaned)
    if final_match:
        thoughts = _clean_block(cleaned[:final_match.start()])
        visible = _strip_wrapping_quotes(_clean_block(final_match.group(1)))
        if visible:
            return ([thoughts] if thoughts else [cleaned]), visible

    quoted_candidate = _strip_wrapping_quotes(_extract_last_quoted_candidate(cleaned))
    if quoted_candidate:
        return [cleaned], quoted_candidate

    return [cleaned], ""


def split_reasoning_blocks(text: str) -> tuple[list[str], str]:
    if not text:
        return [], ""

    thoughts = [
        cleaned
        for cleaned in (_clean_block(match.group(1)) for match in _THINK_BLOCK_RE.finditer(text))
        if cleaned
    ]

    visible = _THINK_BLOCK_RE.sub("", text)
    visible = _THINK_TAG_RE.sub("", visible)
    visible = _clean_block(visible)

    plain_thoughts, plain_visible = _split_plain_reasoning(visible)
    if plain_thoughts:
        thoughts.extend(plain_thoughts)
        visible = plain_visible

    visible = _clean_block(visible)
    return thoughts, visible
