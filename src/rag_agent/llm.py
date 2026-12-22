"""Chat model selection, the RAG prompt, and an offline extractive stub model."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag_agent.config import Settings
from rag_agent.embeddings import tokenize

NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using only the numbered sources below.
Rules:
- Every sentence of your answer must end with at least one citation such as [1] or [2][3].
- Cite only source numbers that appear in the sources.
- Do not use outside knowledge. If the sources do not answer the question, reply exactly:
{NO_ANSWER}
- Be brief: at most four sentences."""

_SOURCE_HEADER_RE = re.compile(r"^\[(\d+)\] \(source: [^)]*\)$", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def format_sources(chunks: list[tuple[str, str, str]]) -> str:
    """Render ``(source, section, text)`` tuples as numbered blocks, starting at [1]."""
    blocks = []
    for i, (source, section, text) in enumerate(chunks, start=1):
        label = f"{source} > {section}" if section else source
        blocks.append(f"[{i}] (source: {label})\n{text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, sources_block: str) -> str:
    return f"Sources:\n\n{sources_block}\n\nQuestion: {question}"


class ExtractiveChatModel(BaseChatModel):
    """Offline stand-in for an LLM.

    It reads the prompt built by :func:`build_user_prompt`, picks the source
    sentences that share the most words with the question and returns them with
    citations. It cannot paraphrase or reason; it exists so the graph, API, tests
    and eval run without network access or API keys.
    """

    max_sentences: int = 2

    @property
    def _llm_type(self) -> str:
        return "extractive-stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = str(messages[-1].content)
        answer = self._answer(prompt)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    def _answer(self, prompt: str) -> str:
        body, _, question = prompt.rpartition("\nQuestion: ")
        q_tokens = set(tokenize(question))
        headers = list(_SOURCE_HEADER_RE.finditer(body))
        scored: list[tuple[int, int, int, str]] = []  # (-score, source no, position, sentence)
        for idx, header in enumerate(headers):
            end = headers[idx + 1].start() if idx + 1 < len(headers) else len(body)
            text = body[header.end() : end]
            # The first line of each chunk is its section heading; skip it.
            lines = text.strip().split("\n", 1)
            content = lines[1] if len(lines) > 1 else lines[0]
            for pos, sentence in enumerate(_SENTENCE_SPLIT_RE.split(content)):
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue
                score = len(q_tokens & set(tokenize(sentence)))
                if score >= 2 or (score == 1 and len(q_tokens) == 1):
                    scored.append((-score, int(header.group(1)), pos, sentence))
        if not scored:
            return NO_ANSWER
        best = sorted(scored)[: self.max_sentences]
        best.sort(key=lambda s: (s[1], s[2]))
        return " ".join(f"{_strip_end(s)} [{n}]." for _, n, _, s in best)


def _strip_end(sentence: str) -> str:
    return sentence.rstrip(" .")


def build_chat_model(settings: Settings) -> BaseChatModel:
    model = settings.llm_model or ""
    match settings.llm_provider:
        case "fake":
            return ExtractiveChatModel()
        case "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model, temperature=settings.llm_temperature)
        case "anthropic":
            from langchain_anthropic import ChatAnthropic

            # ChatAnthropic's pydantic aliases confuse mypy; the call itself is valid.
            return ChatAnthropic(  # type: ignore[call-arg]
                model_name=model, temperature=settings.llm_temperature
            )
        case "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
            )
