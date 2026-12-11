from __future__ import annotations

import re

# Matches numbers, versions, percentages, and HTTP/error codes (e.g. 429, 503, v2, 100%)
_NUM_RE = re.compile(r"\b(?:v?\d+(?:\.\d+)?%?)\b", re.IGNORECASE)

# Matches capitalized entities / acronyms (e.g. Python, Redis, SQL, NoSQL, France, Germany)
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9+#-]{1,}\b|\b[A-Z]{2,}\b")

_COMMON_SENTENCE_STARTERS = frozenset({
    "What", "Why", "How", "When", "Where", "Who", "Which",
    "Explain", "Describe", "Compare", "Contrast", "Architect",
    "Design", "Write", "List", "Give", "Tell", "Can", "Could",
    "Would", "Should", "Is", "Are", "Do", "Does", "The", "A", "An",
    "In", "On", "For", "To", "With", "Using",
})


def _extract_entities_and_numbers(text: str) -> tuple[set[str], set[str]]:
    numbers = {m.lower() for m in _NUM_RE.findall(text)}
    entities: set[str] = set()
    for match in _ENTITY_RE.finditer(text):
        tok = match.group(0)
        # Skip generic question starters at index 0
        if match.start() == 0 and tok in _COMMON_SENTENCE_STARTERS:
            continue
        if tok in _COMMON_SENTENCE_STARTERS and len(tok) > 3 and not tok.isupper():
            continue
        entities.add(tok.lower())
    return numbers, entities


def has_entity_or_number_mismatch(query: str, cached_prompt: str) -> tuple[bool, str | None]:
    """
    Fast (<0.1ms) false-hit guard:
    Rejects a semantic cache hit when concrete numbers/codes (e.g. 429 vs 503)
    or named entities/languages/technologies (e.g. France vs Germany, SQL vs NoSQL)
    differ between the incoming query and the cached prompt.
    """
    q_nums, q_ents = _extract_entities_and_numbers(query)
    c_nums, c_ents = _extract_entities_and_numbers(cached_prompt)

    if q_nums != c_nums and (q_nums or c_nums):
        return True, f"numeric_mismatch({sorted(q_nums)} vs {sorted(c_nums)})"

    if q_ents != c_ents and (q_ents and c_ents):
        return True, f"entity_mismatch({sorted(q_ents)} vs {sorted(c_ents)})"

    return False, None
