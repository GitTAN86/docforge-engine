# DocForge — Agent & Engineering Guidelines

## Project Overview
DocForge is an evaluation-driven, model-agnostic Document Intelligence engine benchmarked on CUAD (Contract Understanding Atticus Dataset) and deployable against both cloud OpenAI-compatible APIs and local on-premise `vLLM` / `Ollama` servers.

## Repository Layout
- `configs/providers.yaml` — OpenAI-compatible provider profiles (`cloud_openai`, `cloud_openrouter`, `local_vllm`, `local_ollama`).
- `schemas/` — YAML domain extraction profiles (e.g., `cuad_contract.yaml`).
- `src/` — Core pipeline modules (`create_splits.py`, `router.py`, `classifier.py`, `chunker.py`, `extractors.py`, `validator.py`, `eval.py`, `api.py`).
- `data/raw/` — Local CUAD dataset (`master_clauses.csv`, `full_contract_txt/`, `full_contract_pdf/`). Excluded from git.
- `data/splits/` — Frozen deterministic splits (`dev_40.json`, `test_60.json`).
- `data/results/` — Evaluation reports and run outputs. Excluded from git.
- `tests/` — Unit and integration tests.
- `decisions.md` — Architecture Decision Records (ADRs).

## Core Engineering Rules
1. **Strict Split Hygiene**:
   - Iterate on prompts, chunking, and model selection using `data/splits/dev_40.json` ONLY.
   - Never tune hyperparameters or prompts on `data/splits/test_60.json`; reserve `test_60.json` for final held-out evaluation.
2. **Zero-Trust Grounding**:
   - Every non-null extracted span must be verifiable against the source document text.
   - Absent clauses must be explicitly returned as `null` / `[]` rather than hallucinated.
3. **Provider Agnosticism**:
   - All LLM/VLM calls must go through the OpenAI-compatible client configured in `configs/providers.yaml`. Never hardcode vendor-specific SDKs or API keys.
4. **Evidence-Backed Changes**:
   - Record significant architectural, parser, or model decisions in `decisions.md` with dev-split benchmark numbers.

## Common Commands
```bash
# Generate deterministic dev/test splits
python3 src/create_splits.py --seed 42

# Run evaluation harness on predictions
python3 -m src.eval --split data/splits/dev_40.json --predictions data/results/preds.json

# Run unit tests
python3 -m unittest discover -s tests -v
```
