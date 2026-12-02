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
