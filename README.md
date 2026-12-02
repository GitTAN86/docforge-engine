# DocForge — Evaluation-Driven Unstructured Document Intelligence Engine

**DocForge** is a containerized, model-agnostic Document Intelligence system designed to ingest unstructured enterprise documents (PDFs, scanned forms, contracts, invoices) and transform them into schema-validated, source-grounded JSON.

Benchmarked rigorously on **CUAD** (Contract Understanding Atticus Dataset) and built for seamless deployment on any company server (on-premise GPU/CPU or cloud endpoints), DocForge treats AI extraction as a measurable engineering discipline rather than a black-box prompt wrapper.

### Core Engineering Principles
* **Evidence-Backed Architecture Decisions:** Every parser, chunking window, and model selection is benchmarked on a frozen **Dev Split** before being promoted—backed by Architecture Decision Records (`decisions.md`).
* **Explicit Cost vs. Latency vs. Recall Trade-offs:** A pre-flight **Document Router** dynamically selects between Native Text parsing, Layout-Aware OCR + LLM, and Multimodal VLM extraction based on document density and visual complexity.
* **Zero-Trust Validation & Anti-Hallucination:** Combines dynamic **Pydantic v2** type enforcement with a deterministic **verbatim substring grounding gate**—rejecting or retrying any extracted field not backed by verifiable source text.
* **Universal Deployment & Dynamic Schemas:** Runs via Docker with pluggable OpenAI-compatible backends (`vLLM`, `Ollama`, or cloud APIs) and supports both predefined domain schemas and **Dynamic Schema Discovery** for unknown document types.

