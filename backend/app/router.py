from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

RouteTier = Literal["SIMPLE", "COMPLEX"]


@dataclass(frozen=True)
class RoutingDecision:
    tier: RouteTier
    complexity_score: float
    signals: list[str]
    target_tier_label: str


class RoutingStrategy(ABC):
    """Strategy interface for classifying prompt complexity and selecting an LLM tier."""

    @abstractmethod
    def route(self, prompt: str) -> RoutingDecision:
        raise NotImplementedError


_HEAVY_KEYWORDS = (
    "architect",
    "architecture",
    "design",
    "trade-off",
    "tradeoff",
    "compare",
    "contrast",
    "analyze",
    "evaluate",
    "prove",
    "derive",
    "step by step",
    "step-by-step",
    "debug",
    "refactor",
    "optimize",
    "distributed",
    "consensus",
    "concurrency",
    "race condition",
    "kubernetes",
    "system design",
    "production",
    "security audit",
    "migration",
    "benchmark",
    "edge cases",
    "complexity",
)

_CODE_OR_STRUCTURAL_RE = re.compile(
    r"(```|SELECT\s+.+FROM|CREATE\s+TABLE|def\s+\w+|class\s+\w+|async\s+def|function\s*\(|=>|\{\s*\n)",
    re.IGNORECASE,
)


class ComplexityRoutingStrategy(RoutingStrategy):
    """
    Deterministic + heuristic complexity scorer (<1ms):
    Routes SIMPLE queries to fast/cheap 8B/Flash models and COMPLEX
    multi-step, architectural, or code-heavy queries to 70B/Pro models.
    """

    def __init__(self, threshold: float = 0.45) -> None:
        self.threshold = threshold

    def route(self, prompt: str) -> RoutingDecision:
        text = prompt.strip()
        lower = text.lower()
        words = text.split()
        word_count = len(words)

        score = 0.0
        signals: list[str] = []

        # 1. Length & multi-sentence depth
        if word_count >= 50:
            score += 0.30
            signals.append(f"long_prompt({word_count}w)")
        elif word_count >= 24:
            score += 0.16
            signals.append(f"medium_prompt({word_count}w)")
        elif word_count <= 10:
            signals.append(f"short_prompt({word_count}w)")

        # 2. Multi-part / compound questions
        q_marks = text.count("?")
        if q_marks >= 2:
            score += 0.18
            signals.append(f"multi_question({q_marks})")

        if re.search(r"(^|\n)\s*(\d+[\.\)]|-|\*)\s+", text):
            score += 0.18
            signals.append("structured_requirements")

        # 3. Reasoning / architecture / trade-off keywords
        matched_kw = [kw for kw in _HEAVY_KEYWORDS if kw in lower]
        if matched_kw:
            kw_boost = min(0.45, 0.18 + 0.09 * (len(matched_kw) - 1))
            score += kw_boost
            signals.append(f"reasoning_terms({','.join(matched_kw[:3])})")

        # 4. Code / SQL / stack-trace presence
        if _CODE_OR_STRUCTURAL_RE.search(text):
            score += 0.25
            signals.append("code_or_schema_detected")

        # 5. Constraint density ("must", "without", "given", "constraints", "latency")
        constraint_hits = sum(
            1
            for term in ("constraint", "must ", "without ", "sla", "p99", "p95", "at scale", "million")
            if term in lower
        )
        if constraint_hits > 0:
            score += min(0.22, constraint_hits * 0.11)
            signals.append(f"constraints({constraint_hits})")

        score = round(min(1.0, max(0.0, score)), 3)
        tier: RouteTier = "COMPLEX" if score >= self.threshold else "SIMPLE"
        if not signals:
            signals.append("concise_factual")

        return RoutingDecision(
            tier=tier,
            complexity_score=score,
            signals=signals,
            target_tier_label="HEAVY (70B / Pro)" if tier == "COMPLEX" else "FAST (8B / Flash)",
        )
