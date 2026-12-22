"""Command line: ``rag-agent ask``, ``rag-agent eval`` and ``rag-agent serve``."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from rag_agent.agent import build_agent
from rag_agent.config import Settings
from rag_agent.evaluate import load_cases, run_eval


def _ask(settings: Settings, question: str, as_json: bool) -> int:
    state = build_agent(settings).ask(question)
    if as_json:
        out = {k: state[k] for k in ("answer", "grounded", "citations")}
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    print(f"Q: {question}")
    print(textwrap.fill(f"A: {state['answer']}", width=96, subsequent_indent="   "))
    for c in state["citations"]:
        where = f"{c['source']} > {c['section']}" if c["section"] else c["source"]
        print(f"   [{c['n']}] {where}")
    return 0


def _eval(settings: Settings, path: Path, min_pass: float, verbose: bool) -> int:
    report = run_eval(build_agent(settings), load_cases(path))
    for case in report.cases:
        mark = "PASS" if case.passed else "FAIL"
        kind = "answerable" if case.answerable else "out-of-scope"
        print(f"{mark}  [{kind:12}] {case.question}")
        if verbose or not case.passed:
            for note in case.notes:
                print(f"      - {note}")
    print()
    print(json.dumps(report.summary(), indent=2))
    if report.pass_rate < min_pass:
        print(f"pass rate {report.pass_rate:.2f} is below --min-pass {min_pass:.2f}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="answer one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--json", action="store_true", help="print JSON")

    p_eval = sub.add_parser("eval", help="run the eval set")
    p_eval.add_argument("--cases", type=Path, default=Path("data/eval.jsonl"))
    p_eval.add_argument("--min-pass", type=float, default=0.8)
    p_eval.add_argument("-v", "--verbose", action="store_true")

    p_serve = sub.add_parser("serve", help="run the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    settings = Settings()

    if args.command == "ask":
        return _ask(settings, args.question, args.json)
    if args.command == "eval":
        return _eval(settings, args.cases, args.min_pass, args.verbose)

    import uvicorn

    from rag_agent.api import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
