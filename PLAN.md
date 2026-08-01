# Challenge 1 — RAG Chatbot: Build Plan & Tracker

Single source of truth. **Both agents (Claude Code = `CC`, agy CLI = `AGY`) update the Status Board after finishing a task.**

---

## 1. Goal

Chatbot answering questions over ≥10 PDFs (each ≥200 pages), free/OSS embeddings + free/OSS vector DB,
2–5s end-to-end, every answer cites `filename + page`. Demo shows ingestion, retrieved chunks, cited answer.

---

## 2. Stack

| Layer | Choice | Why |
|---|---|---|
| Language / deps | Python 3.12 + `uv` | already installed |
| PDF text | PyMuPDF (`fitz`) | fast; page no. + bbox in one pass |
| OCR | RapidOCR-ONNXRuntime | Tesseract binary not installed on this box; RapidOCR is pip-only, Apache-2.0 |
| OCR trigger | page with `< OCR_MIN_CHARS` native text → rasterize @200dpi → OCR | avoids OCR'ing thousands of native pages |
| Cleaning | repeated-line frequency → strip headers/footers; `langdetect` for language | deterministic, no model |
| Chunking | 800 tokens / 120 overlap (15%), `tiktoken` cl100k, sentence-boundary aware | in spec (500–1000 / 10–30%), deterministic → reproducible |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d, MIT) via `sentence-transformers` | ~15ms/query CPU, free |
| Vector DB | Qdrant in Docker, HNSW (`m=16, ef_construct=100`) | free/OSS, real ANN index (qdrant-client local mode is brute-force, so we use the container) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top-20 → top-5 | ~200ms CPU, toggleable |
| LLM | Google AI Studio `gemini-3.1-flash-lite` via `google-genai` SDK, `thinking_budget=0` | free tier; measured 850ms–1.8s so generation isn't the bottleneck |
| API | FastAPI — `/query`, `/health` | the measurement point for latency |
| UI | Streamlit, 3 panes: ingestion status \| retrieved chunks + scores \| cited answer | covers the "retrieval visualization" deliverable |

### Latency budget (target ≤5s p95, expect ~2s p50)

| Stage | Budget |
|---|---|
| Query embed | 30 ms |
| Qdrant ANN top-20 | 25 ms |
| Cross-encoder rerank | 200 ms |
| Gemini stream (TTFT + 400 tok) | 1.2–2.0 s |
| Overhead | 100 ms |

Embed + rerank models load once at API startup, never per request.
Levers if we overshoot: `RERANK_ENABLED=false`, `TOP_K_FINAL=3`, lower `LLM_MAX_OUTPUT_TOKENS`.

---

## 3. Corpus (≥10 PDFs × ≥200 pages)

`scripts/fetch_corpus.py` downloads from stable public URLs and asserts page count ≥200:

- 8 × OpenStax CC-BY textbooks (Biology, Physics, Psychology, Macroeconomics, Chemistry, US History, Calculus, Astronomy) — 600–1500pp each
- 1 × public annual report — ~250pp
- 1 × **scanned** PDF (image-only) — exercises the OCR path

Writes `data/corpus_manifest.json` (filename, url, pages, ocr_pages).

---

## 4. Repo structure

```
challenge-1-rag-chatbot/
├── PLAN.md
├── README.md
├── pyproject.toml
├── .env / .env.example      # .env gitignored
├── docker-compose.yml       # qdrant
├── data/
│   ├── pdfs/                # gitignored
│   ├── corpus_manifest.json
│   └── eval/goldens.jsonl
├── src/rag/
│   ├── models.py            # shared dataclasses (§5)
│   ├── config.py            # reads .env
│   ├── extract.py           # PyMuPDF + OCR fallback -> PageText[]
│   ├── clean.py             # header/footer strip, normalize, lang detect
│   ├── chunk.py             # deterministic token chunker -> Chunk[]
│   ├── embed.py             # bge-small wrapper
│   ├── store.py             # Qdrant create/upsert/search
│   ├── ingest.py            # CLI: pdfs -> chunks -> vectors -> qdrant
│   ├── retrieve.py          # ANN search + rerank
│   ├── generate.py          # Gemini call, grounded prompt, citations
│   ├── pipeline.py          # answer(query) -> Answer + timings
│   └── api.py               # FastAPI
├── ui/app.py                # Streamlit
└── scripts/
    ├── fetch_corpus.py
    └── evaluate.py          # R@k, MRR, p50/p95 latency, citation acc, hallucination
```

---

## 5. Shared contracts — freeze before parallel work

`src/rag/models.py`. Both agents import from here; nobody redefines.

```python
class PageText(BaseModel):
    doc_id: str; filename: str; page: int
    text: str; via_ocr: bool; lang: str

class Chunk(BaseModel):
    chunk_id: str          # f"{doc_id}:{page}:{ordinal}" — deterministic
    doc_id: str; filename: str
    page_start: int; page_end: int
    bbox: tuple[float,float,float,float] | None
    text: str; token_count: int; via_ocr: bool

class Hit(BaseModel):
    chunk: Chunk; score: float; rerank_score: float | None

class Answer(BaseModel):
    text: str
    citations: list[dict]   # {filename, page, chunk_id}
    hits: list[Hit]
    timings_ms: dict[str, float]
```

API: `POST /query {"q": str, "top_k": int=5}` → `Answer` · `GET /health` → `{status, collection, vector_count}`

---

## 6. Work split & tasks

**Rule:** CC owns `src/rag/*`. AGY owns corpus, API, UI, eval, README. Neither edits the other's files — cross-cutting needs go on the Status Board.

### Phase 0 — foundation (blocking, CC)
- [x] P0.0 `.env` + `.env.example`
- [x] P0.1 `pyproject.toml`, `.gitignore`, `docker-compose.yml`
- [x] P0.2 `models.py` + `config.py` — freezes §5 (added `Block` so bbox reaches chunks)

### Phase 1 — parallel
**CC — ingestion & retrieval core**
- [x] C1.1 `extract.py` — PyMuPDF text+bbox, OCR fallback per page
- [x] C1.2 `clean.py` — header/footer removal, normalize, langdetect
- [x] C1.3 `chunk.py` — deterministic 800/120 chunker with metadata
- [x] C1.4 `embed.py` — bge-small, batched
- [x] C1.5 `store.py` — Qdrant HNSW collection, upsert, search
- [x] C1.6 `ingest.py` — CLI orchestrator with progress

**AGY — corpus & eval inputs**  *(AGY out of quota; CC took over everything below)*
- [~] A1.1 `scripts/fetch_corpus.py` — written by AGY, bug-fixed by CC, **download in progress**
- [ ] A1.2 `data/eval/goldens.jsonl` — via `scripts/make_goldens.py` (CC, written, needs corpus)
- [x] A1.3 Gemini key smoke-tested — CC, works, 850ms

### Phase 2
- [x] C2.1 `retrieve.py` — top-20 ANN → rerank → top-5 (CC)
- [x] C2.2 `generate.py` — grounded prompt, `[filename p.N]` citations, refuse-if-unsupported (CC)
- [x] C2.3 `pipeline.py` — orchestrate + per-stage timings (CC)
- [x] A2.1 `api.py` — FastAPI, models warm-loaded at startup (CC)
- [x] A2.2 `ui/app.py` — Streamlit demo: chat, sources, retrieved chunks, latency breakdown (CC)
- [x] A2.3 `scripts/evaluate.py` + `scripts/make_goldens.py` (CC) — written, need the corpus to run
- [ ] A2.4 `README.md` — setup, run, demo walkthrough, real metrics (CC, last)

### Phase 3 — integration (CC drives)
- [ ] I3.1 Full ingest on real corpus; record chunk count + wall time
- [ ] I3.2 Latency tuning until p95 ≤ 5s
- [ ] I3.3 Run `evaluate.py`, paste real metrics into README
- [ ] I3.4 End-to-end demo rehearsal

---

## 7. Notes

- **Free-tier rate limits.** AI Studio free tier is quota'd per minute. `evaluate.py`'s 30-query burst can trip 429s → backoff + pacing. Not a demo-time issue (one query at a time).
- **Latency reported as measured.** p50 and p95 both go in the README, whatever they come out to.
- **Compliance.** Embeddings (bge-small, MIT), vector DB (Qdrant, Apache-2.0), reranker, OCR, extraction all free/OSS. Only the LLM is hosted, which the challenge permits ("open-source or hosted").

---

## 8. Status Board  *(newest at top)*

| Date | Agent | Task | Status | Notes |
|---|---|---|---|---|
| 2026-08-01 | CC | **I3.4 demo verified in browser — ALL DONE** | ✅ | Streamlit driven live: asked "How does natural selection lead to divergence of character?" → answered **from the OCR'd scanned book** citing p.107 and p.99, 2,774ms, all 5 chunks showing the OCR badge |
| 2026-08-01 | CC | A2.4 README with real metrics | ✅ | p50 2,430 / p95 2,910ms · R@5 0.700 · hallucination 0.000. Includes the k=8 counter-result and the miss breakdown |
| 2026-08-01 | CC | I3.3 final eval at shipped config | ✅ | k=5 quality metrics **reproduced exactly** across two runs (0.667 / 0.000), confirming the k=8 regression was real, not noise |
| 2026-08-01 | CC | I3.2 latency/quality tuning — **`top_k_final` stays 5** | ✅ | Recall curve showed R@8=0.767 is the ceiling (reranker never ranks gold below 8), so tried k=8. It **raised recall but hurt answers**: citation accuracy 0.667→0.600, hallucination 0.000→0.100. More chunks = more distractors. Reverted; both runs kept (`results.json`, `results_topk8.json`) |
| 2026-08-01 | CC | Miss diagnosis | ✅ | Of 9 misses: 5 embedding misses (not in top-100, the real ceiling — would need `bge-base`), 2 outside the top-20 ANN window, 2 retrieved but below k=5. Several goldens reference "exercise 7"/"Example 28.8" labels that recur hundreds of times — unresolvable by design, kept in the denominator anyway |
| 2026-08-01 | CC | SDK-level retry disabled | ✅ | `google-genai` retries 429s itself (5 attempts, ≤60s backoff), hiding a **57.5s quota wait inside a latency sample**. Set `HttpRetryOptions(attempts=1)` so `retry_429()` is the only layer and the counter is truthful. Max latency dropped 57,522ms → 6,767ms |
| 2026-08-01 | CC | Free-tier rate limit handled (R1 realised) | ✅ | Free tier is **15 req/min**; 1.5s pacing was ~40/min and lost 13 of 30 goldens to 429s. Added `retry_429()` honouring the API's own `retryDelay`, paced goldens at 4.6s and eval at 9s (2 calls/question). **`evaluate.py` excludes any query that hit a 429 from latency stats** so waiting on quota never masquerades as slow retrieval |
| 2026-08-01 | CC | A1.2 goldens generated | ✅ | 30 questions across 10 of 12 docs, incl. one from the OCR'd scanned book |
| 2026-08-01 | CC | I3.1 re-ingest done | ✅ | **9,218 vectors** (was 9,245). NIST 488→462 chunks; all other docs unchanged, confirming the fix only touched stacked-header docs |
| 2026-08-01 | CC | Header/footer stripping bug fixed | ✅ | Detector only looked at the outermost block per page; NIST stacks 5 boilerplate lines, so every chunk carried ~40 tokens of "NIST SP 800-53, REV. 5 … available free of charge from: https://doi.org/…". Now scans a 3-block band at each edge. Strips 7.0% of NIST chars, 1.6–2.7% on textbooks |
| 2026-08-01 | CC | I3.1 full ingest | ✅ | **12 docs, 9,572 pages → 9,245 chunks, 275 OCR pages, 29.5 min.** Scanned book: 220/220 pages OCR'd in 13.8 min |
| 2026-08-01 | CC | Cross-corpus retrieval verified | ✅ | Biology 2.65s, Darwin **2.42s answered from the OCR'd scan** (rerank 6.32), NIST correctly refused (retrieved chunks were index/glossary, not requirements) |
| 2026-08-01 | CC | Corpus assembled | ✅ | 12 PDFs / 9,572 pages, all ≥200pp. Original scanned pick was 401 lending-restricted; archive.org pre-OCRs all scans, so `make_scanned.py` strips the text layer off a real Darwin scan (0 chars native, verified) |
| 2026-08-01 | CC | `build_manifest.py`, `README.md` | ✅ | Manifest exits non-zero if <10 PDFs meet ≥200pp. README metrics left as a placeholder until the eval runs |
| 2026-08-01 | CC | OCR path verified + 2 bugs fixed | ✅ | RapidOCR works (space ratio 0.11 vs 0.118 native). Fixed line-break hyphens ("sup- ports") and a block-offset desync the fix introduced. ~6s/page → the 220pp scanned PDF will cost ~20min one-time |
| 2026-08-01 | CC | Fixed `pix.pdfrepr()` in agy's `fetch_corpus.py` | ✅ | Method doesn't exist in this PyMuPDF; the scanned-PDF fallback would have crashed. Now uses `insert_image`, raster DPI 100→150 |
| 2026-08-01 | CC | Took over A2.1 `api.py`, A2.2 `ui/app.py` | ✅ | See quota row below |
| 2026-08-01 | **AGY** | **Quota exhausted — resets in ~7 days** | ⛔ | AGY-2 died before writing anything. AGY-1 still running `fetch_corpus.py`. **CC now owns all remaining tasks** |
| 2026-08-01 | CC | Chunker overshoot fixed | ✅ | Was max 1719 tok (out of the 500–1000 spec). Now capped: median 773, max 800, 0 out of spec |
| 2026-08-01 | CC | C2.1–C2.3 retrieve/generate/pipeline | ✅ | Gemini verified: grounded answer 1.8s, refusal 1.1s, fabricated citations filtered |
| 2026-08-01 | CC | **Model changed** → `gemini-3.1-flash-lite` | ✅ | `gemini-2.5-flash-lite` returns 404 "no longer available to new users". Benchmarked alternatives: 3.1-flash-lite **850ms** (accepts `thinking_budget=0`), 3.5-flash-lite 1447ms (rejects it), flash-lite-latest 1487ms, 2.0-flash-lite 429. `generate.py` drops the thinking knob automatically if a model rejects it |
| 2026-08-01 | CC | C1.1–C1.6 extract/clean/chunk/embed/store/ingest | ✅ | Chunker verified deterministic, 810 tok, spans pages, bbox propagates |
| 2026-08-01 | CC | P0.1–P0.2 deps, docker, models, config | ✅ | `uv sync` done; Qdrant healthy on :6333 |
| 2026-08-01 | CC | Plan trimmed, Ollama removed | ✅ | Approved; starting Phase 0 |
| 2026-08-01 | CC | P0.0 `.env` + `.env.example` | ✅ | Key supplied |

---

## 9. Definition of done

- [x] `docker compose up` + `uv run python -m rag.ingest` ingests 10+ PDFs, ≥200pp each
      → **12 PDFs, 9,572 pages, 9,218 chunks, 28.9 min**
- [x] FastAPI + Streamlit give a working chat
      → verified in-browser; `/query` + `/health` import clean
- [x] Every answer shows filename + page(s), with the source chunk viewable
      → Sources list + expandable chunks with ANN/rerank scores, tokens, OCR badge
- [x] p50/p95 latency measured and recorded in README
      → **p50 2,430ms · p95 2,910ms**, inside the 2–5s target
- [x] Eval table (R@5, MRR, citation accuracy, hallucination rate) in README
      → R@5 0.700 · MRR 0.586 · citations 0.667 · **hallucination 0.000**
- [x] OCR path proven on ≥1 scanned PDF (manifest shows `ocr_pages > 0`)
      → 275 OCR pages; a live query answered **from the scanned book** with page citations
