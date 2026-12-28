# Patram 1.5 — "Read, Then Retrieve"

An experiment-driven Multi-Document RAG and empirical benchmarking system built around **`bharatgenai/Patram1.5-7B`** (32,768-token context, multi-image input, promptable OCR 3.0, and native legibility/abstention detection).

> **Headline Finding (Real Kaggle GPU T4 ×2 Run):**
> **`Patram 1.5 + Vision-Verified RAG` boosts Answer Accuracy by `+31.2 pts` over `PyMuPDF + Tesseract` (`75.0%` vs `43.8%`) and hits `100.0%` on complex merged-header tables (`0.0%` baseline)** — while safely abstaining on **`4/4`** unanswerable & blurred scans (0 hallucinations vs. 2 hallucinated baseline answers).

---

## Real Empirical Results (`bharatgenai/Patram1.5-7B` — Production GPU Mode)

- **Hardware & Runtime:** Kaggle free **GPU T4 ×2** (32 GB total VRAM, FP16, `device_map="auto"` with `max_memory={0: "9GiB", 1: "13GiB"}`)
- **Model Stack:** `bharatgenai/Patram1.5-7B` (`transformers==4.57.6`, `trust_remote_code=True`), `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` (CPU to protect T4 VRAM), `FAISS` + `BM25Okapi`
- **Artifacts:** [kaggle_eval.json](results/kaggle_eval.json) • [kaggle_summary.md](results/kaggle_summary.md) • [charts/](results/charts/)
- **Scope:** 6 multi-page PDF pages (prose, merged-header table, chart + circular ISO-27001 stamp, heavily blurred tax annexure, PII invoice, partly blurred delivery seal) × 16 queries (`en`, `hi`, `unanswerable`, `illegible`).

### Summary Table Across All 6 Experimental Axes

| Axis | Variant | R@3 | Ans Acc | Cite Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Reader** | Baseline (`PyMuPDF+Tesseract`) | 100.0% | 43.8% | 93.8% | 0.0% | 0.0% | 40.0% | 0.00 | 56 | 0.00 |
| **Reader** | **Patram 1.5 (OCR 3.0 + Vision)** | 92.9% | **75.0%** | 81.2% | **100.0%** | **50.0%** | 28.6% | 34.75 | 222 | 14.34 |
| **Format** | Markdown Only | 92.9% | 50.0% | 81.2% | 100.0% | 50.0% | 33.3% | 30.77 | 167 | 0.00 |
| **Format** | HTML Only | 92.9% | 50.0% | 56.2% | 100.0% | 0.0% | 18.2% | 35.38 | 245 | 0.00 |
| **Format** | JSON Only | 100.0% | 56.2% | 62.5% | 100.0% | 50.0% | 20.0% | 36.57 | 252 | 0.00 |
| **Format** | Adaptive Router | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |
| **Parsing** | Whole-Page | 92.9% | 43.8% | 50.0% | 66.7% | 0.0% | 50.0% | 16.56 | 104 | 0.00 |
| **Parsing** | **Cropped (Layout)** | 92.9% | 50.0% | **75.0%** | **100.0%** | 0.0% | 28.6% | 34.75 | 222 | 0.00 |
| **Chunking** | Fixed-Size | 100.0% | 56.2% | 81.2% | 66.7% | 50.0% | 33.3% | 34.75 | 222 | 0.00 |
| **Chunking** | **Structure-Aware** | **100.0%** | **56.2%** | **81.2%** | **100.0%** | **50.0%** | 33.3% | 34.75 | 222 | 0.00 |
| **Chunking** | Multi-Vector (Parent-Child) | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |
| **QA Mode** | Text-Only RAG | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |
| **QA Mode** | **Vision-Verified RAG** | 92.9% | **75.0%** | **81.2%** | **100.0%** | **50.0%** | 28.6% | 34.75 | 222 | 14.65 |
| **Cross-Lingual** | Direct Multilingual (`bge-m3`) | 92.9% | 75.0% | 81.2% | 100.0% | 50.0% | 28.6% | 34.75 | 222 | 14.48 |
| **Cross-Lingual** | Hybrid Translate + Dense | 92.9% | 75.0% | 81.2% | 100.0% | 50.0% | 28.6% | 34.75 | 222 | 14.68 |

### 5 Key Empirical Takeaways

1. **Retrieve-in-Text, Answer-in-Vision is the biggest QA lever (`+25.0 pts`):** Passing top-2 original page images back into Patram 1.5 lifted overall accuracy from `50.0%` → **`75.0%`** and rescued the circular ISO-27001 stamp (`IND-2025-Q4`), invoice totals/GSTIN, and prose values at `~14.65 s/q`.
2. **Structure-Aware Chunking beats Fixed-Size (`+33.3 pts` Table Acc) and Multi-Vector (`+6.2 pts` Ans Acc, `+7.1 pts` R@3):** Keeping tables/forms atomic prevents mid-row splits, whereas VLM-generated summaries occasionally drop exact numeric/code tokens.
3. **Cropped Layout Parsing beats Whole-Page (`+33.3 pts` Table Acc, `+25.0 pts` Cite Acc)** at a `2.1×` latency cost (`34.75` vs `16.56 s/pg`).
4. **Adaptive Format Routing saves `12%` tokens vs. JSON Only** (`222` vs `252 tok/pg`) while keeping `100.0%` Table Acc (`Markdown`: `167 tok/pg`).
5. **`BAAI/bge-m3` eliminates the need for query translation on Hindi → English:** Both `Direct Multilingual` and `Hybrid Translate + Dense` scored **`100.0%` Hindi R@3 / `66.7%` Hindi Accuracy**.

### Honest Failure-Mode Analysis

- **Three-Way Abstention (`Abst. F1 = 28.6%` vs `40.0%` baseline):** Patram 1.5 safely abstained on **`4/4`** unanswerable & blurred queries (**`0` hallucinations** — Baseline hallucinated on both blurred scans!). However, zero-shot Patram 1.5 collapsed `illegible` → `not_found` (`NF Recall = 100%`, `IL F1 = 0%`). Combining VLM abstention with deterministic **Laplacian blur-gating** (`format_router.py`) cleanly separates `Not Found` from `Illegible — Needs Human Review`.
- **Hindi Table Unit Miss (`hi_table_1`):** Retrieved Page 2 correctly (`R@3 = 100%`) and cited it, but returned FY25 North Region revenue (`513 INR Crores`) instead of YoY revenue growth (`+24.6%`).
- **T4 Multi-Image Budget (`en_chart_1`):** Capped at `max_vision_pages=2` on T4 16GB; increasing to 3 pages on L4/A100 avoids dropping chart context.

---

## Winning Features (All Toggleable via `configs/default.yaml` & CLI)

1. **Adaptive Format Routing (`--format adaptive`)** — Prose/charts/stamps → Markdown, complex tables → HTML, forms/invoices → JSON.
2. **Three-Way Abstention** — `Answered` vs. `Not Found` vs. `Illegible — Needs Human Review` with cropped region verification.
3. **Retrieve-in-Text, Answer-in-Vision (`--qa-mode vision_verify`)** — Multi-image verification over top candidate pages (< 32,768 tokens).
4. **Privacy-at-the-Source (`--privacy-mode`)** — Redacts names, phone numbers, emails, addresses, PAN/Aadhaar *during reading* before logs/index.
5. **Cross-Lingual Benchmark** — `direct_multilingual` (`BAAI/bge-m3`) vs. `hybrid_translate` (Hindi→English expansion + BM25 + dense + reranker).

## Reproducing Locally & on Kaggle GPU

### Local Interactive Demo (8GB RAM, `--mock` mode)
```bash
cd patram-read-retrieve
pip install streamlit pyyaml numpy pandas pillow scikit-learn
streamlit run app.py
```

### Real GPU Benchmark (Free Kaggle T4 ×2)
Open [notebooks/run_kaggle_benchmark.ipynb](notebooks/run_kaggle_benchmark.ipynb) on Kaggle with **GPU T4 ×2**, **Internet on**, and Kaggle Secret `HF_TOKEN` (after accepting access at [bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B)). Note: `bharatgenai/Patram1.5-7B` requires **`transformers==4.57.6`** (not `v5.x`).
