# langgraph-rag-agent

[![CI](https://github.com/tahirs95/langgraph-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tahirs95/langgraph-rag-agent/actions/workflows/ci.yml)

A small, production-style template for a retrieval-augmented generation (RAG) agent:
a LangGraph workflow behind a FastAPI service, answers with checked citations, and an
eval script you can run in CI. It runs fully offline by default, so you can clone it and
see it work before adding an API key.

![Demo: two questions and the eval run](docs/demo.png)

## The problem it solves

Most RAG demos are a notebook that calls an LLM with some retrieved text. Moving that to
a service raises the same questions every time:

- How do I stop the model from answering when the documents do not cover the question?
- How do I know the citations point at text that was actually retrieved?
- How do I notice when a prompt, model or chunking change makes answers worse?
- How do I test all of this without paying for API calls?

This repo answers each one in a few hundred lines of typed Python that you can read in
one sitting and then change.

## How it works

```mermaid
flowchart LR
    Q([question]) --> R[retrieve<br/>top-k chunks]
    R --> G{grade<br/>score >= min_score?}
    G -- no chunks --> D[decline:<br/>no answer]
    G -- some chunks --> L[generate<br/>LLM with numbered sources]
    L --> C[check_citations<br/>drop invalid, reject uncited]
    C --> A([answer + citations])
    D --> A
    subgraph Index at start-up
      F[data/docs/*.md] --> S[split by heading<br/>and size] --> V[(in-memory<br/>vector store)]
    end
    V -.-> R
```

- **retrieve**: similarity search in an in-memory vector store (`langchain_core`).
- **grade**: drops chunks below `RAG_MIN_SCORE`. If nothing is left, the graph goes
  straight to **decline** and the LLM is never called.
- **generate**: the prompt numbers each source `[1]`, `[2]`... and tells the model to
  cite them and to answer "I don't know based on the provided documents." otherwise.
- **check_citations**: removes citation numbers that do not match a retrieved chunk. An
  answer with no valid citation is replaced by the "I don't know" answer, so an uncited
  answer is never returned as grounded.

Code layout:

```
src/rag_agent/
  config.py      settings from RAG_* environment variables
  ingest.py      load, split and index Markdown/text files
  embeddings.py  local hashing embeddings + OpenAI/Ollama
  llm.py         prompt, provider selection, offline extractive stub
  graph.py       the LangGraph workflow
  agent.py       wires the pieces together
  api.py         FastAPI app (/health, /ask)
  evaluate.py    eval metrics
  cli.py         rag-agent ask | eval | serve
data/docs/       sample documents (a fictional app called Quillpad)
data/eval.jsonl  eval questions, including out-of-scope ones
```

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tahirs95/langgraph-rag-agent.git
cd langgraph-rag-agent
uv sync

uv run rag-agent ask "How long is the Team plan trial?"
uv run rag-agent eval
uv run rag-agent serve          # http://127.0.0.1:8000/docs
```

Call the API:

```bash
curl -s -X POST localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "What is the API rate limit per token?"}'
```

```json
{
  "answer": "Each token can make 120 requests per minute [1]. ...",
  "grounded": true,
  "citations": [
    {"n": 1, "id": "api.md#1", "source": "api.md", "section": "Rate limits", "snippet": "..."}
  ]
}
```

With Docker:

```bash
docker compose up --build
```

Use your own documents by replacing the files in `data/docs/` (Markdown or `.txt`). They
are indexed when the process starts.

## Using a real model

By default the agent uses `ExtractiveChatModel`, a stub that copies the source sentences
sharing the most words with the question, and `HashingEmbeddings`, a bag-of-words
embedding. Neither needs a network or a key. To use a real provider, install its extra and
set environment variables (or copy `.env.example` to `.env`):

```bash
uv sync --extra openai
export RAG_LLM_PROVIDER=openai RAG_LLM_MODEL=<model name> OPENAI_API_KEY=...
export RAG_EMBEDDING_PROVIDER=openai RAG_EMBEDDING_MODEL=<embedding model name>
export RAG_MIN_SCORE=0.3   # tune this for your embedding model
uv run rag-agent eval
```

`RAG_LLM_PROVIDER` can be `fake`, `openai`, `anthropic` or `ollama`;
`RAG_EMBEDDING_PROVIDER` can be `hashing`, `openai` or `ollama`. Model names are
required for real providers, on purpose: pick a current one from your provider.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_DOCS_DIR` | `data/docs` | Folder of `.md` / `.txt` files to index |
| `RAG_LLM_PROVIDER` | `fake` | `fake`, `openai`, `anthropic`, `ollama` |
| `RAG_LLM_MODEL` | | Model name; required unless provider is `fake` |
| `RAG_LLM_TEMPERATURE` | `0` | Sampling temperature |
| `RAG_EMBEDDING_PROVIDER` | `hashing` | `hashing`, `openai`, `ollama` |
| `RAG_EMBEDDING_MODEL` | | Required unless provider is `hashing` |
| `RAG_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `RAG_TOP_K` | `4` | Chunks retrieved per question |
| `RAG_MIN_SCORE` | `0.2` | Minimum cosine similarity to keep a chunk |
| `RAG_CHUNK_SIZE` | `800` | Max characters per chunk |
| `RAG_CHUNK_OVERLAP` | `100` | Overlap when a long paragraph is cut |

## The eval

`data/eval.jsonl` has one JSON object per line:

```json
{"question": "How long is the Team plan trial?", "answerable": true,
 "expected_sources": ["billing.md"], "must_include": ["14-day"]}
{"question": "What is the capital of Australia?", "answerable": false}
```

`rag-agent eval` reports:

- **retrieval_hit_rate**: an expected source was among the retrieved chunks.
- **citation_accuracy**: the answer cites at least one source, and only expected ones.
- **keyword_recall**: every `must_include` string appears in the answer.
- **refusal_accuracy**: out-of-scope questions were declined.

It exits non-zero when the pass rate is below `--min-pass` (default 0.8), so CI fails on
a regression. With the offline stub the current result is 12 of 14 cases. The two
failures are real limits of word-overlap matching, and they are left in on purpose: one
answer misses the sentence about the conflict copy, and "signed" also matches "sign up"
in an unrelated document. A real model and real embeddings should fix both; re-run the
eval to check.

## Honest limits

- **Tested here only with the offline stub model and hashing embeddings.** The OpenAI,
  Anthropic and Ollama code paths are a few lines each and are checked to construct
  correctly, but they were not called against live APIs.
- The stub "LLM" is extractive. It cannot paraphrase, combine facts or reason. It exists
  to make the graph, API, tests and eval run without keys.
- Hashing embeddings are lexical, not semantic: synonyms do not match.
- The vector store is in memory and rebuilt at start-up. For more than a few thousand
  chunks, swap `InMemoryVectorStore` for a persistent store (pgvector, Qdrant, Chroma...);
  the graph only depends on the `VectorStore` interface.
- Citation checking verifies that cited numbers point at retrieved chunks. It does not
  verify that the cited chunk supports the sentence (that needs an extra model call).
- No auth, rate limiting or streaming in the API; add them for your setting.
- CI builds the Docker image and checks `/ask` on every push. `docker compose up` itself has only been checked for valid config, not run.

## Development

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
uv run rag-agent eval
uv run python scripts/render_demo.py   # regenerates docs/demo.png from real output
```

CI (`.github/workflows/ci.yml`) runs lint, type checks, tests and the eval on Python 3.12
and 3.13, then builds the Docker image and smoke-tests `/ask`.

## License

[MIT](LICENSE) © 2026 Muhammad Tahir
