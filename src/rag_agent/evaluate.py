"""A small, dependency-free eval: retrieval hit rate, citation accuracy and refusals.

Each line of the eval file is a JSON object::

    {"question": "...", "answerable": true,
     "expected_sources": ["billing.md"], "must_include": ["14 days"]}

For unanswerable questions the agent must decline (``grounded`` is false).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_agent.agent import RAGAgent


@dataclass
class CaseResult:
    question: str
    answerable: bool
    passed: bool
    retrieval_hit: bool
    citations_ok: bool
    keywords_ok: bool
    answer: str
    notes: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    cases: list[CaseResult]

    @property
    def pass_rate(self) -> float:
        return sum(c.passed for c in self.cases) / len(self.cases) if self.cases else 0.0

    def summary(self) -> dict[str, Any]:
        answerable = [c for c in self.cases if c.answerable]
        unanswerable = [c for c in self.cases if not c.answerable]

        def rate(items: list[CaseResult], attr: str) -> float:
            return round(sum(bool(getattr(c, attr)) for c in items) / len(items), 3) if items else 0

        return {
            "cases": len(self.cases),
            "pass_rate": round(self.pass_rate, 3),
            "retrieval_hit_rate": rate(answerable, "retrieval_hit"),
            "citation_accuracy": rate(answerable, "citations_ok"),
            "keyword_recall": rate(answerable, "keywords_ok"),
            "refusal_accuracy": rate(unanswerable, "passed"),
        }


def load_cases(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_eval(agent: RAGAgent, cases: list[dict[str, Any]]) -> EvalReport:
    results: list[CaseResult] = []
    for case in cases:
        question = case["question"]
        answerable = bool(case.get("answerable", True))
        state = agent.ask(question)
        answer = state["answer"]
        notes: list[str] = []

        if not answerable:
            declined = not state["grounded"]
            if not declined:
                notes.append("should have declined")
            results.append(CaseResult(question, False, declined, True, True, True, answer, notes))
            continue

        expected = set(case.get("expected_sources", []))
        retrieved = {c["source"] for c in state.get("retrieved", [])}
        cited = {c["source"] for c in state["citations"]}
        retrieval_hit = bool(expected & retrieved)
        citations_ok = bool(cited) and cited <= expected
        keywords = [k.lower() for k in case.get("must_include", [])]
        keywords_ok = all(k in answer.lower() for k in keywords)

        if not retrieval_hit:
            notes.append(f"expected {sorted(expected)} in retrieved {sorted(retrieved)}")
        if not citations_ok:
            notes.append(f"cited {sorted(cited)}, expected subset of {sorted(expected)}")
        if not keywords_ok:
            notes.append(f"missing keywords {[k for k in keywords if k not in answer.lower()]}")
        passed = retrieval_hit and citations_ok and keywords_ok
        results.append(
            CaseResult(
                question, True, passed, retrieval_hit, citations_ok, keywords_ok, answer, notes
            )
        )
    return EvalReport(results)
