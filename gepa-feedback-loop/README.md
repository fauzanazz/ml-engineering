# GEPA Feedback Loop

A traced prompt-optimization demo for Indonesian banking intent classification. It evaluates a baseline, simulates production traffic, harvests failures, uses GEPA to improve the system prompt, and evaluates the result on an untouched holdout set.

```mermaid
flowchart LR
  A[Baseline eval] --> B[Traced traffic]
  B --> C[Harvest failures]
  C --> D[GEPA optimization]
  D --> E[Holdout re-eval]
```

## Setup

```bash
uv sync
cp .env.example .env  # then set LLM_API_KEY
# Or export GEMINI_API_KEY from an existing environment.
```

Gemini is the default OpenAI-compatible provider. `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and `REFLECTION_MODEL` can point the same code at another compatible endpoint. Without `LOGFIRE_TOKEN`, Logfire keeps local spans and does not require cloud authentication.

## Commands

```bash
uv run pytest -q
uv run gepa-loop-eval --data data/holdout.jsonl
uv run gepa-loop-traffic --data data/traffic.jsonl
uv run gepa-loop-harvest
uv run gepa-loop-optimize --max-metric-calls 60
uv run gepa-loop-run --max-metric-calls 60
```

The full loop writes the optimized prompt and traffic run under `artifacts/`, then prints and writes the baseline/optimized macro-F1 comparison under `reports/`.

```text
baseline macro_f1: 0.7500
optimized macro_f1: 0.8333
harvested: 4
delta: +0.0833
```
