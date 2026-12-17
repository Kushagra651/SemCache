from __future__ import annotations

import re

# Matches numbers, versions, percentages, and HTTP/error codes (e.g. 429, 503, v2, 100%)
_NUM_RE = re.compile(r"\b(?:v?\d+(?:\.\d+)?%?)\b", re.IGNORECASE)

# Matches capitalized entities / acronyms (e.g. Python, Redis, SQL, NoSQL, France, Germany)
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9+#-]{1,}\b|\b[A-Z]{2,}\b")

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

_COMMON_SENTENCE_STARTERS = frozenset({
    "What", "Why", "How", "When", "Where", "Who", "Which",
    "Explain", "Describe", "Compare", "Contrast", "Architect",
    "Design", "Write", "List", "Give", "Tell", "Can", "Could",
    "Would", "Should", "Is", "Are", "Do", "Does", "The", "A", "An",
    "In", "On", "For", "To", "With", "Using",
})

_NEGATION_TOKENS = frozenset({
    "not", "no", "never", "without", "neither", "nor", "none",
    "don't", "doesn't", "didn't", "can't", "cannot", "won't",
    "wouldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
})

# Directional & technical antonym pairs that share high dense cosine similarity
_ANTONYM_PAIRS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"enable", "enabled", "enabling"}), frozenset({"disable", "disabled", "disabling"})),
    (frozenset({"increase", "increasing", "grow", "raise"}), frozenset({"decrease", "decreasing", "shrink", "lower"})),
    (frozenset({"fast", "faster", "fastest"}), frozenset({"slow", "slower", "slowest"})),
    (frozenset({"lose", "losing", "loss"}), frozenset({"gain", "gaining"})),
    (frozenset({"allow", "permit"}), frozenset({"block", "deny", "forbid", "prevent"})),
    (frozenset({"add", "insert", "create"}), frozenset({"remove", "delete", "drop"})),
    (frozenset({"pros", "advantages", "benefits"}), frozenset({"cons", "disadvantages", "drawbacks"})),
    (frozenset({"easy", "easier", "easiest"}), frozenset({"hard", "harder", "hardest", "difficult"})),
    (frozenset({"best"}), frozenset({"worst"})),
    (frozenset({"before"}), frozenset({"after"})),
    (frozenset({"encrypt", "encryption"}), frozenset({"decrypt", "decryption"})),
    (frozenset({"encode", "encoding"}), frozenset({"decode", "decoding"})),
    (frozenset({"sync", "synchronous"}), frozenset({"async", "asynchronous"})),
    (frozenset({"mutable"}), frozenset({"immutable"})),
    (frozenset({"stateful"}), frozenset({"stateless"})),
    (frozenset({"frontend", "client"}), frozenset({"backend", "server"})),
)


def _extract_entities_and_numbers(text: str) -> tuple[set[str], set[str]]:
    numbers = {m.lower() for m in _NUM_RE.findall(text)}
    entities: set[str] = set()
    for match in _ENTITY_RE.finditer(text):
        tok = match.group(0)
        if match.start() == 0 and tok in _COMMON_SENTENCE_STARTERS:
            continue
        if tok in _COMMON_SENTENCE_STARTERS and len(tok) > 3 and not tok.isupper():
            continue
        entities.add(tok.lower())
    return numbers, entities


def _has_polarity_or_antonym_conflict(q_words: set[str], c_words: set[str]) -> str | None:
    q_neg = bool(q_words & _NEGATION_TOKENS)
    c_neg = bool(c_words & _NEGATION_TOKENS)
    if q_neg != c_neg:
        return "negation_polarity_mismatch"

    for side_a, side_b in _ANTONYM_PAIRS:
        q_a, q_b = bool(q_words & side_a), bool(q_words & side_b)
        c_a, c_b = bool(c_words & side_a), bool(c_words & side_b)
        # Reject when one prompt strictly uses side A and the other strictly uses side B
        if (q_a and not q_b and c_b and not c_a) or (q_b and not q_a and c_a and not c_b):
            a_tok = sorted((q_words | c_words) & side_a)[0]
            b_tok = sorted((q_words | c_words) & side_b)[0]
            return f"antonym_mismatch({a_tok} vs {b_tok})"

    return None


def has_entity_or_number_mismatch(query: str, cached_prompt: str) -> tuple[bool, str | None]:
    """
    Fast (<0.1ms) false-hit guard:
    Rejects a semantic cache hit when concrete numbers/codes (429 vs 503),
    named entities/technologies (France vs Germany, SQL vs NoSQL),
    negation polarity ("should I use" vs "should I not use"), or directional
    antonyms ("enable WAL" vs "disable WAL", "lose weight" vs "gain weight") differ.
    """
    q_nums, q_ents = _extract_entities_and_numbers(query)
    c_nums, c_ents = _extract_entities_and_numbers(cached_prompt)

    if q_nums != c_nums and (q_nums or c_nums):
        return True, f"numeric_mismatch({sorted(q_nums)} vs {sorted(c_nums)})"

    if q_ents != c_ents and (q_ents and c_ents):
        return True, f"entity_mismatch({sorted(q_ents)} vs {sorted(c_ents)})"

    q_words = set(_WORD_RE.findall(query.lower()))
    c_words = set(_WORD_RE.findall(cached_prompt.lower()))
    polarity_reason = _has_polarity_or_antonym_conflict(q_words, c_words)
    if polarity_reason is not None:
        return True, polarity_reason

    return False, None
