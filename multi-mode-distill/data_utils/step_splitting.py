"""Pure-stdlib reasoning step splitting utilities shared by data tools and datasets."""

import re

STEP_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:(?:#+|[-*+])[ \t]+)*(?:\*\*|__)?step[ \t]+\d+(?:[ \t]*(?:\*\*|__))?[ \t]*(?:[:.\-)]|$)"
)


def _trimmed_spans(text, intervals):
    spans = []
    for raw_start, raw_end in intervals:
        start, end = raw_start, raw_end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
    return spans


def split_reasoning_step_spans(text, separator="\n"):
    """Split a response into trimmed character spans, preferring `Step <N>` headers."""
    if not text or not text.strip():
        return []
    matches = list(STEP_HEADER_RE.finditer(text))
    if len(matches) >= 2:
        boundaries = [0] + [match.start() for match in matches[1:]] + [len(text)]
        return _trimmed_spans(text, zip(boundaries, boundaries[1:]))

    candidates = []
    custom_sep = separator if separator not in ("\n", "\n\n") else None
    for sep in (custom_sep, "\n\n", "\n"):
        if sep and sep not in candidates:
            candidates.append(sep)
    for sep in candidates:
        sep_matches = list(re.finditer(re.escape(sep), text))
        if not sep_matches:
            continue
        intervals = []
        cursor = 0
        for match in sep_matches:
            intervals.append((cursor, match.start()))
            cursor = match.end()
        intervals.append((cursor, len(text)))
        spans = _trimmed_spans(text, intervals)
        if len(spans) >= 2:
            return spans

    return _trimmed_spans(text, [(0, len(text))])


def split_text_steps(text, separator="\n"):
    """Normalize newlines and split text into non-empty reasoning step strings."""
    if not isinstance(text, str) or not text.strip():
        return []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    spans = split_reasoning_step_spans(normalized, separator)
    return [normalized[start:end] for start, end in spans]
