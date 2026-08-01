# RAG Chatbot over a Large PDF Corpus

Ask questions against 12 PDFs (9,572 pages) and get answers in a few seconds, each one
citing the source PDF and page. Open-source embeddings, open-source vector DB, OCR for
scanned pages.

---

## Stack

| Layer | Choice | Licence |
|---|---|---|
| PDF text + layout | PyMuPDF | AGPL / open |
| OCR | RapidOCR (ONNXRuntime) | Apache-2.0 |
| Chunking | tiktoken `cl100k_base`, 800 tok / 120 overlap | MIT |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d) | MIT |
| Vector DB | Qdrant, HNSW `m=16 ef_construct=100` | Apache-2.0 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 |
| LLM | Google AI Studio `gemini-3.1-flash-lite` | hosted, free tier |
| API / UI | FastAPI + Streamlit | MIT / Apache-2.0 |

Everything except the LLM is free and open-source. The challenge permits an
"open-source **or hosted**" LLM; the hosted call is what keeps generation inside the
latency budget on a CPU-only laptop.

---

## Setup

```bash
# 1. dependencies
uv sync

# 2. API key — get a free one at https://aistudio.google.com/apikey
cp .env.example .env      # then set GOOGLE_API_KEY

# 3. vector DB
docker compose up -d      # Qdrant on :6333

# 4. corpus (~1 GB, mostly OpenStax textbooks)
uv run python scripts/fetch_corpus.py
uv run python scripts/make_scanned.py    # builds the image-only PDF for the OCR path
uv run python scripts/build_manifest.py

# 5. ingest
uv run python -m rag.ingest --recreate
```

Then run either front end:

```bash
uv run streamlit run ui/app.py                  # demo UI
uv run uvicorn rag.api:app --port 8000          # REST API
```

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"q":"What is photosynthesis?"}' | jq
```

---

## How it works

```
PDF ──► PyMuPDF text + bbox ──┐
                              ├──► clean ──► chunk ──► bge-small ──► Qdrant (HNSW)
        page has <100 chars ──┘
        └─► rasterize 200dpi ─► RapidOCR

query ──► bge-small ──► Qdrant top-20 ──► cross-encoder rerank top-5 ──► Gemini ──► answer + citations
```

**Extraction.** PyMuPDF pulls text blocks with bounding boxes. Any page with under 100
characters of native text is rasterized and sent to OCR, so a scanned page inside an
otherwise-native book is still picked up. Line-break hyphens ("sup-" / "ports") are
rejoined.

**Cleaning.** Headers and footers are found by frequency: the first and last block of
every page is reduced to a template with digits blanked, and templates recurring on 25%+
of pages are dropped. Language is detected per page with a fixed seed.

**Chunking is deterministic** — the same PDF always produces the same `chunk_id`s
(`{doc_id}:{page}:{ordinal}`), so re-ingesting is idempotent and embeddings are
reproducible. Text is split into sentences, packed to 800 tokens with 120 tokens of
overlap, and a chunk is closed *before* it would overflow, so nothing exceeds the budget.
Chunks carry filename, page range, and a bounding box.

**Retrieval** pulls 20 candidates from the HNSW index, reranks with a cross-encoder, and
keeps the top 5.

**Generation** is instructed to answer only from the supplied sources, cite every factual
sentence as `[filename p.N]`, and reply "I could not find this in the provided documents."
otherwise. Citations are then **parsed and verified against the chunks actually
retrieved** — a citation naming a file or page that was not retrieved is discarded, so a
fabricated reference cannot reach the user.

---

## Corpus

12 PDFs, 9,572 pages, every one ≥200 pages. See `data/corpus_manifest.json`.

| File | Pages | | File | Pages |
|---|---:|---|---|---:|
| biology_2e | 1,578 | | us_history | 1,046 |
| college_physics | 1,424 | | university_physics_vol2 | 820 |
| precalculus | 1,156 | | principles_of_management | 673 |
| financial_accounting | 1,055 | | sociology_2e | 509 |
| nist_sp_800_53 | 492 | | business_ethics | 377 |
| fed_annual_report_2023 | 222 | | scanned_origin_of_species | 220 |

`scanned_origin_of_species.pdf` is a real archive.org scan of Darwin's *On the Origin of
Species* (1859) with its **invisible OCR text layer stripped** by
`scripts/make_scanned.py`, leaving only the page photographs. archive.org OCRs everything
it scans, so an untouched copy would have been read as native text and never exercised
the OCR path. It is not presented as a found-in-the-wild scan.

---

## Results

Measured on this machine (Ryzen 7 6800HS, 8 cores, CPU-only — no GPU) against the full
9,218-chunk index. Reproduce with `uv run python scripts/evaluate.py`; raw output in
`data/eval/results.json`.

### Latency — target 2–5s

| | ms |
|---|---:|
| **p50** | **2,430** |
| **p95** | **2,910** |
| mean | 2,706 |
| max | 11,364 |

**p95 of 2.9s sits inside the 2–5s requirement.** One outlier of 11.4s in 30 queries was a
slow upstream call, not retrieval. Typical breakdown:

| Stage | ms | Where |
|---|---:|---|
| Query embed | ~20 | local CPU |
| Qdrant ANN top-20 | ~20 | local Docker |
| Cross-encoder rerank | ~850 | local CPU |
| Gemini generate | ~1,550 | network |

The reranker is the largest local cost. `RERANK_ENABLED=false` removes ~850ms if a tighter
budget matters more than ordering quality.

Queries that hit a free-tier 429 are **excluded** from these percentiles — waiting on a
quota is not system latency. Zero queries were excluded in this run. This mattered: the
`google-genai` SDK retries 429s internally (5 attempts, up to 60s backoff), which had
buried a 57.5s quota wait inside one latency sample. The client now sets
`HttpRetryOptions(attempts=1)` so our own retry is the only layer and the timings are real.

### Quality — 30 questions

| Metric | Value |
|---|---:|
| Recall@5 | 0.700 |
| Recall@1 | 0.500 |
| MRR | 0.586 |
| Citation accuracy | 0.667 |
| **Hallucination rate** | **0.000** |

Hallucination is judged by an LLM asking whether every claim is supported by the retrieved
chunks; a refusal counts as grounded, not as a hallucination. **No answer in 30 was
unsupported.** That is the payoff from two design choices: the prompt refuses rather than
guesses, and citations are verified against the chunks actually retrieved, so a fabricated
reference is dropped before it reaches the user.

### Why not more chunks?

`top_k_final=8` is tempting — recall@8 is the ceiling the reranker can reach, since it
never ranks a gold chunk below 8. It makes answers worse:

| | `top_k=5` (shipped) | `top_k=8` |
|---|---:|---:|
| Recall@k | 0.700 | **0.767** |
| MRR | 0.586 | **0.596** |
| Citation accuracy | **0.667** | 0.600 |
| Hallucination rate | **0.000** | 0.100 |
| p50 / p95 ms | 2,430 / 2,910 | 2,438 / 2,817 |

More chunks surface more correct passages *and* more distractors; the model cites less
precisely and starts hallucinating. Retrieval recall is an intermediate metric — optimising
it degraded the thing users actually receive. Shipped at 5. Both runs are kept
(`results.json`, `results_topk8.json`).

### Where the 9 misses come from

| Cause | Count | Fix |
|---|---:|---|
| Embedding miss — gold chunk not in top 100 | 5 | larger embedding model (`bge-base`) |
| Outside the top-20 ANN window (ranks 32, 77) | 2 | raise `TOP_K_ANN`, costs rerank time |
| Retrieved but below rank 5 | 2 | raise `TOP_K_FINAL` — see above, not worth it |

Embedding recall is the real ceiling, not the reranker or the LLM.

**A caveat on the number itself.** The golden questions are LLM-generated from sampled
chunks (`scripts/make_goldens.py`), not human-written. Several ask things like *"the
function defined for exercise 7"* or *"the mass of an electron in Example 28.8"* — labels
that recur hundreds of times across a 1,156-page textbook and are unresolvable without the
page number. Those stay in the denominator rather than being filtered out to flatter the
score, so 0.700 understates real-world retrieval.

### Ingestion

| | |
|---|---|
| Documents | 12 |
| Pages | 9,572 |
| Chunks indexed | 9,218 |
| Pages via OCR | 275 |
| Wall time | 28.9 min |

Of the 275 OCR'd pages, 220 are the scanned book; the other 55 are image-only plates found
inside otherwise-native textbooks, caught by the per-page fallback.

---

## Configuration

All knobs live in `.env`. The ones that matter for latency:

| Setting | Default | Effect |
|---|---|---|
| `TOP_K_ANN` | 20 | candidates reranked; the dominant local cost |
| `TOP_K_FINAL` | 5 | chunks sent to the LLM |
| `RERANK_ENABLED` | true | set false to drop ~1s |
| `LLM_MAX_OUTPUT_TOKENS` | 400 | caps generation time |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP_TOKENS` | 800 / 120 | changing these invalidates the index |

---

## Layout

```
src/rag/
  models.py     shared contracts
  config.py     .env settings
  extract.py    PyMuPDF + OCR fallback
  clean.py      header/footer removal, normalize, language
  chunk.py      deterministic token chunker
  embed.py      bge-small
  store.py      Qdrant
  ingest.py     ingestion CLI
  retrieve.py   ANN + rerank
  generate.py   prompting, citation parsing/verification
  pipeline.py   query -> Answer, with timings
  api.py        FastAPI
ui/app.py       Streamlit demo
scripts/        corpus fetch, scanned-PDF builder, manifest, goldens, evaluation
```
