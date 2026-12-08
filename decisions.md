# Architecture Decision Records (`decisions.md`)

All major design, modeling, and evaluation choices in DocForge are documented here as ADRs backed by dataset analysis or `dev_40.json` benchmark evidence.

---

## ADR-001: Stratified 40/60 CUAD Split & 10-Category Evaluation Profile
- **Date**: 2026-12-03
- **Status**: Accepted
- **Context**:
  `data/raw/master_clauses.csv` contains 510 contracts across 41 CUAD categories. Inspection revealed:
  - 497 contracts resolve cleanly to both `data/raw/full_contract_txt/*.txt` and `data/raw/full_contract_pdf/**/*.pdf`; 13 rows have filename/encoding/missing-file discrepancies.
  - Clause prevalence varies widely across categories (e.g., `Document Name` 100%, `Parties` 99.8% vs. `Notice Period To Terminate Renewal` 21.8%, `Renewal Term` 34.5%, `Termination For Convenience` 35.9%, `Cap On Liability` 53.9%).
  - `Notice Period To Terminate Renewal- Answer` uses a space after the hyphen (`- Answer`), unlike the other `-Answer` columns.
- **Decision**:
  1. Filter to contracts with verified `.txt` and `.pdf` paths on disk, then use deterministic iterative multi-label stratification (`seed=42`) to produce `data/splits/dev_40.json` (40 contracts) and `data/splits/test_60.json` (60 contracts).
  2. Focus the core CUAD schema (`schemas/cuad_contract.yaml`) on 10 representative categories: 6 structured metadata fields (`Document Name`, `Parties`, `Agreement Date`, `Effective Date`, `Expiration Date`, `Governing Law`) and 4 complex legal clauses (`Renewal Term`, `Notice Period To Terminate Renewal`, `Termination For Convenience`, `Cap On Liability`).
- **Consequences**:
  Both splits preserve dataset prevalence (especially for rarer clauses) and guarantee zero overlap and valid file paths for both text-based and PDF/VLM pipelines.

---

## ADR-002: OpenAI-Compatible Provider Abstraction (`configs/providers.yaml`)
- **Date**: 2026-12-03
- **Status**: Accepted
- **Context**:
  DocForge must run seamlessly across cloud APIs (OpenAI, OpenRouter) during prototyping and on-premise GPU/CPU servers (`vLLM`, `Ollama`) in enterprise deployments.
- **Decision**:
  Standardize all model inference around the OpenAI Chat Completions / Structured Outputs API surface configured declaratively in `configs/providers.yaml`, with environment-variable credential lookup and per-provider capability flags (`supports_structured_outputs`, `supports_vision`).
- **Consequences**:
  Switching between local and cloud models requires only changing `--provider` / `default_provider` without modifying extractor code.

---

## ADR-003: Python 3.13 Virtual Environment & Pre-Flight Routing Thresholds
- **Date**: 2026-12-03
- **Status**: Accepted
- **Context**:
  macOS system `/usr/bin/python3` is Python 3.9.6 (EOL October 2025), which is unsupported by modern `pymupdf` (`2.2`) and `onnxruntime` (`1.32.0`) wheels. Meanwhile, `/opt/homebrew/bin/python3.13` (3.13.13) is installed alongside `/opt/homebrew/bin/python3.14` (3.14.5).
  Additionally, `src/router.py` requires deterministic, explainable pre-flight routing across `.txt`, native `.pdf`, scanned `.pdf`, and image inputs.
- **Decision**:
  1. Isolate project dependencies in `.venv/` on **Python 3.13.13** (leaving system Python untouched) with pinned versions in `requirements.txt` (`pymupdf==2.2`, `openai==3.63.0`, `rapidocr==3.10.0`, `onnxruntime==1.32.0`, `pillow==13.0.0`, `pyyaml==6.0.4`, `pytest==9.2.0`).
  2. Set deterministic pre-flight routing thresholds in `RouterConfig`:
     - `min_chars_per_page: 150.0` and `min_total_chars: 50`: PDFs below either threshold route to `ocr_llm` (low text density) or `multimodal_vlm` (when `image_block_ratio >= 0.5`).
     - `max_image_block_ratio: 0.5`: PDFs with >= 50% image blocks route to `multimodal_vlm` even when text is present.
     - Plain `.txt` routes to `native_text`; standalone images route to `multimodal_vlm`; `force_mode` overrides any heuristic for controlled benchmarking.
- **Consequences**:
  All Sprint 1 and Sprint 2 modules and `pytest` tests run reproducibly inside `.venv/` without affecting global system Python, and every routing decision is logged with an explicit `route_reason`.


---

## ADR-004: Context Window Constraint on Local Apple Silicon Hardware (`default_num_ctx=4096`)
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context & Empirical Finding**:
  Running `src.run_benchmark` against `local_ollama` (`qwen3-vl:4b` on Apple M2 with `11.8 GiB` total GPU VRAM and `default_num_ctx=4096`) on raw PDF contracts from `data/splits/dev_40.json` failed with `openai.BadRequestError: Error code: 400 - the prompt is longer than the context length currently available to the model`. Unchunked commercial contracts in CUAD range up to ~209 KB (~50,000+ tokens), exceeding a 4,096-token working window once system instructions and schema definitions are included.
- **Decision**:
  1. Preserve Ollama's conservative default memory allocation on the `11.8 GiB` M2 GPU rather than forcing an oversized global context window that triggers macOS memory swapping.
  2. Validate end-to-end extraction and scoring on short contracts (`< 8,000` characters) first to establish a working single-pass baseline.
  3. Solve long-document context limits architecturally in Sprint 3 (`src/chunker.py`) via section-aware sliding window chunking and Map-Reduce consolidation so the engine works reliably on memory-constrained company servers.
- **Trade-offs**:
  Keeping a tight per-call token budget protects local GPU VRAM and keeps per-request latency predictable, at the cost of requiring multi-chunk extraction and cross-chunk conflict resolution for long contracts.


---

## ADR-005: Suppressing `qwen3-vl:4b` Reasoning Exhaustion & Silent Empty Fallbacks
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context & Empirical Finding**:
  Our first live 1-contract baseline on `RMRGROUPINC_01_22_2020-EX-99.1-JOINT FILING AGREEMENT` (`local_ollama` / `qwen3-vl:4b`) took `85.23s` and scored `F1=0.000` (`tp=0, tn=7, fn_missed=3`). Diagnostic inspection showed that `qwen3-vl:4b` emitted `7,806` characters into a separate `reasoning` field, hit `finish_reason='length'` at `max_tokens=2048` (`completion_tokens=2048`), and returned `message.content=''`. `src/extractors.py` previously fell back via `content or "{}"`, silently scoring the truncated response as all-null.
- **Decision**:
  1. Set `reasoning_effort: "none"` under `local_ollama` in `configs/providers.yaml` and raise `defaults.max_tokens` from `2048` to `4096`, forwarding `reasoning_effort` (and `extra_body`) in `src/extractors.py`. (Note: Ollama's OpenAI-compatible `/v1/chat/completions` endpoint silently ignores `think: false`, which is only valid on Ollama's native `/api/chat` endpoint, and maps `reasoning_effort: "none"` to `think: false`.)
  2. Strip inline `<think>...</think>` tags when present, record `finish_reason` in telemetry, and raise an explicit `ValueError` whenever `finish_reason == "length"` or `message.content` is empty/whitespace.
- **Trade-offs**:
  Disabling thinking trades hidden chain-of-thought for fast, deterministic structured JSON output and prevents truncated runs from masquerading as valid all-null predictions.
