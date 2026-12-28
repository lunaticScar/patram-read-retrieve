# 3-Minute Submission Video Script — Patram 1.5 "Read, Then Retrieve"

**Target Length:** `2:55` (leaves 5s buffer under 3:00)  
**Setup Before Recording:**
1. Run `streamlit run app.py` in `patram-read-retrieve/` (full-screen browser, zoom 100%).
2. Keep the **Empirical Ablation Results** tab ready (now loaded with real Kaggle GPU `bharatgenai/Patram1.5-7B` charts & tables!).
3. Close unrelated tabs/notifications.

---

### [0:00 – 0:25] Hook & Thesis (Show Title + Architecture Banner)
> *"Most PDF chatbots flatten every page with classic OCR and hope RAG figures it out. When we ask: **what is the best way to turn Patram 1.5's output into a multi-document RAG system?** — the winning answer is a clear finding, backed by real GPU numbers.*  
> *We built **Patram 1.5: Read, Then Retrieve** — a modular benchmark comparing readers, output formats, layout cropping, chunking, vision verification, and cross-lingual Hindi-to-English retrieval on **`bharatgenai/Patram1.5-7B`**."*

---

### [0:25 – 1:45] Live Interactive Demo (`🎥 Interactive Multi-Doc RAG Demo` tab)

- **[0:25 – 0:42] Adaptive Format Routing (`Table (EN)` preset → click *Ask Patram RAG*):**
  > *"First, **Adaptive Format Routing** sends prose to Markdown, complex merged-header tables to HTML preserving `rowspan` and `colspan`, and invoices to JSON. Click any `[Doc, Page X]` citation to jump straight to the source page — and toggle **Raw Patram Output** to inspect the structured HTML."*
  *(Action: click citation button → toggle to Raw Patram Structured Output.)*

- **[0:42 – 1:00] Privacy-at-the-Source (`Invoice (PII)` preset → toggle *Privacy-at-the-Source* ON → click *Ask Patram RAG*):**
  > *"Second, **Privacy-at-the-Source**: before a single token enters logs or the vector index, Patram redacts names, phones, emails, PAN/Aadhaar, and addresses right during reading. Toggle it on — zero PII leaks into the JSON payload."*
  *(Action: show `[REDACTED_NAME]`, `[REDACTED_PHONE]`, `[REDACTED_EMAIL]`, `[REDACTED_GOV_ID]` in Raw Output.)*

- **[1:00 – 1:18] Hindi → English Cross-Lingual (`Hindi → EN` preset → click *Ask Patram RAG*):**
  > *"Third, ask in **Hindi over English PDFs** — here, 'What was FY25 revenue growth for North Region?' It retrieves Page 2 directly and cites the exact source."*

- **[1:18 – 1:32] Vision-Verified Chart/Stamp (`Chart / Stamp` preset → click *Ask Patram RAG*):**
  > *"Fourth, **Retrieve-in-Text, Answer-in-Vision**: we retrieve top candidate pages via text, then send the original page images back into Patram 1.5 to read visual elements OCR misses — like this circular ISO-27001 stamp, `IND-2025-Q4`."*

- **[1:32 – 1:45] Three-Way Abstention (`Illegible Scan` preset → click *Ask Patram RAG*):**
  > *"Finally, **Three-Way Abstention**: instead of hallucinating on a blurred legacy scan, it flags **Illegible — Needs Human Review** and surfaces the exact cropped region."*

---

### [1:45 – 2:40] Real GPU Benchmark Findings (`📊 Empirical Ablation Results` tab)
*(Action: switch to **Empirical Ablation Results** tab, scroll cleanly across the 4 KPI cards & PNG charts.)*

> *"Now the real numbers — run on **Kaggle free GPU T4 ×2** in FP16 with real `bharatgenai/Patram1.5-7B` weights (`transformers==4.57.6`) and `BAAI/bge-m3`:*
> 1. ***Patram 1.5 beats PyMuPDF + Tesseract by `+31.2 pts`*** *— **`75.0%` vs `43.8%` Answer Accuracy**, and **`100.0%` vs `0.0%`** on complex tables.*
> 2. ***Vision-Verified RAG is the single biggest QA lever*** *— **`+25.0 pts` over Text-Only (`75.0%` vs `50.0%`)**, recovering chart, invoice, and stamp answers.*
> 3. ***Structure-Aware chunking beats Fixed-Size (`100%` vs `66.7%` Table Acc)*** *— and even beat Multi-Vector summaries (`100%` vs `92.9%` R@3) because raw VLM summaries occasionally drop exact codes.*
> 4. ***Cropped layout parsing beats Whole-Page*** *(`100%` vs `66.7%` Table Acc, `+25 pts` Citation Acc) at `2.1×` parse time.*
> 5. ***`BAAI/bge-m3` nails Hindi→English directly*** *— **`100%` Recall@3 / `66.7%` Accuracy**, tying Hybrid Translate + Dense with no external translator.*
> 6. ***And our honest failure finding:*** *Patram 1.5 refused to guess on **all 4/4** unanswerable and blurred scans (zero hallucinations vs. 2 hallucinated baseline answers) — but zero-shot collapsed `Illegible` into `Not Found` (`Abst. F1 = 28.6%`). Pairing the VLM with deterministic Laplacian blur-gating closes that gap."*

---

### [2:40 – 2:55] Closing Takeaway
> *"So our recipe for turning Patram 1.5 into a production multi-doc RAG system is simple: **Cropped layout + Structure-Aware atomic chunks + `bge-m3` retrieval + Vision-Verified answering on the top candidate pages + blur-gated abstention.** Everything is open, modular, and reproducible in one repo. Thanks!"*
