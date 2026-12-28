# Submission Form Kit — Patram 1.5 "Read, Then Retrieve"

Copy and paste each section directly into the submission portal.

---

## 1. Title *
```text
Patram 1.5: Read, Then Retrieve — Empirical Multi-Document RAG Benchmark & Demo
```

## 2. Description *
*(Markdown / formatted — ready to paste)*

```markdown
Most PDF chatbots flatten every page with classic OCR and hope RAG figures it out. We built an **experiment-driven Multi-Document RAG & benchmarking system** on real open-weights **`bharatgenai/Patram1.5-7B`** weights to answer one question with numbers: **what is the best way to turn Patram 1.5’s OCR 3.0 output into accurate, citation-grounded QA across many documents?**

### Headline Findings (Real Kaggle Free GPU T4 ×2 Run — FP16, `transformers==4.57.6`)
- **+31.2 pts vs. Classic OCR (`PyMuPDF + Tesseract`):** `75.0%` vs `43.8%` Answer Accuracy — and **`100.0%` vs `0.0%`** on complex merged-header tables (`rowspan`/`colspan`).
- **+25.0 pts from “Retrieve-in-Text, Answer-in-Vision”:** Passing the top candidate page images back into Patram 1.5 lifted accuracy from `50.0%` → **`75.0%`**, citation accuracy from `75.0%` → **`81.2%`**, and rescued circular stamps (`IND-2025-Q4`), invoice totals/GSTIN, and prose turnaround.
- **Structure-Aware Chunking beats Fixed-Size (`+33.3 pts` Table Acc)** and even beat Multi-Vector summaries (`100.0%` vs `92.9%` R@3) by keeping tables atomic and preserving exact identifiers.
- **Cropped Layout Parsing beats Whole-Page (`+33.3 pts` Table Acc, `+25.0 pts` Citation Acc)** at a `2.1×` parse latency trade-off (`34.75` vs `16.56 s/pg`).
- **Adaptive Format Routing saves `12%` tokens vs. JSON-only** (`222` vs `252 tok/pg`) while maintaining `100.0%` Table Accuracy.
- **Cross-Lingual (Hindi → English):** `BAAI/bge-m3` direct multilingual retrieval tied Hybrid Translate + Dense at **`100.0%` Hindi Recall@3 / `66.7%` Hindi Accuracy** — no external translator needed.
- **Honest Abstention Analysis:** Patram 1.5 safely abstained on **4/4** unanswerable & blurred queries (**0 hallucinations** vs. 2 hallucinated baseline answers), but zero-shot collapsed `Illegible` → `Not Found` (`Abst. F1 = 28.6%`). Pairing the VLM with deterministic Laplacian blur-gating closes that gap.

### 5 Toggleable Features
1. **Adaptive Format Routing** (`markdown` / `html` / `json` / `adaptive`)
2. **Three-Way Abstention** (`Answered` vs `Not Found` vs `Illegible — Needs Human Review` with cropped region surfaced)
3. **Retrieve-in-Text, Answer-in-Vision** (multi-image verification within 32,768 tokens)
4. **Privacy-at-the-Source** (redacts names, phones, emails, addresses, PAN/Aadhaar *during OCR reading* before logs or vector index)
5. **Cross-Lingual Retrieval Benchmark** (Hindi queries over English PDFs)

### Tech Stack & Reproducibility
- `bharatgenai/Patram1.5-7B` (`transformers==4.57.6`, `trust_remote_code=True`, multi-GPU `device_map="auto"`)
- `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `FAISS`, `BM25Okapi`, `PyMuPDF`, `pytesseract`, `Streamlit`
- Includes a reproducible free **Kaggle GPU T4 ×2 notebook** (`notebooks/run_kaggle_benchmark.ipynb`), full **CLI** (`parse | index | query | evaluate`), local **`--mock` mode** (8GB RAM), and interactive **2-column Streamlit demo** (`app.py`).
```

## 3. Theme *
Pick whichever dropdown option best matches:
- **Document AI / OCR / RAG / Open-Weights LLMs / Multilingual AI** (in that priority order).

## 4. Snapshots (JPG/PNG, < 3 MB each)
All 5 benchmark charts are already ready and **50–75 KB each**:
- `results/charts/reader_comparison.png` (75 KB)
- `results/charts/qa_mode_comparison.png` (62 KB)
- `results/charts/format_comparison.png` (73 KB)
- `results/charts/format_tokens.png` (50 KB)
- `results/charts/cross_lingual_comparison.png` (68 KB)

*Recommended extras:* Take **2–3 screenshots** of your running `streamlit run app.py` UI (e.g., HTML Table + clickable citation, Privacy-at-the-Source `[REDACTED_*]` JSON view, and Illegible blurred crop warning).

## 5. Video URL *
- Record a `2:55` video following `SUBMISSION_VIDEO_SCRIPT.md`.
- Upload to **YouTube (Unlisted or Public)**, **Loom**, or **Google Drive ("Anyone with the link can view")** and paste the URL.

## 6. Presentation * (REQUIRED — max 50 MB)
- **Ready to upload immediately:** `Patram_1.5_Read_Then_Retrieve_Deck.pdf` (**10 slides, 16:9, ~1.7 MB**).

## 7. Demo Link *
Deploy `app.py` for **free in ~2 minutes** on **Streamlit Community Cloud**:
1. Push `patram-read-retrieve/` to a public GitHub repo (`.gitignore` already excludes `artifacts/`, `.zip`, and duplicate `results/patram_kaggle_results/`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → connect your GitHub repo.
3. Set **Main file path:** `app.py` *(if the repo root is the parent folder, use `patram-read-retrieve/app.py`)*.
4. In **Advanced settings**, note that `app.py` runs interactively in `--mock` CPU mode while displaying your real Kaggle GPU results from `results/kaggle_eval.json` and `results/charts/*.png`. *(Tip: if full `requirements.txt` installs slowly on free cloud CPU, temporarily copy `requirements-demo.txt` as `requirements.txt` or set Python 3.11.)*
5. Paste the live `https://your-app.streamlit.app` URL into **Demo Link**.

## 8. Repository URL
Run inside `c:\Users\awast\OneDrive\Desktop\patram\patram-read-retrieve`:
```powershell
git init
git add .
git commit -m "Patram 1.5 Read, Then Retrieve — real GPU benchmark, demo UI & deck"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/patram-read-retrieve.git
git push -u origin main
```
Paste `https://github.com/YOUR_USERNAME/patram-read-retrieve` into **Repository URL**.
