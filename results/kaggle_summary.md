# Patram 1.5 "Read, Then Retrieve" — Empirical Ablation Report

> **Execution Mode:** `PRODUCTION` | **Timestamp:** `2026-12-26T15:55:55+00:00` | **Queries:** `16` | **Pages:** `6`

## Axis: Reader

| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (PyMuPDF+Tesseract)** | 100.0% | 100.0% | 43.8% | 93.8% | 0.0% | 0.0% | 40.0% | 0.00 | 56 | 0.00 |
| **Patram 1.5 (OCR 3.0 + Vision)** | 92.9% | 92.9% | 75.0% | 81.2% | 100.0% | 50.0% | 28.6% | 34.75 | 222 | 14.34 |

## Axis: Output Format

| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Markdown Only** | 92.9% | 92.9% | 50.0% | 81.2% | 100.0% | 50.0% | 33.3% | 30.77 | 167 | 0.00 |
| **HTML Only** | 92.9% | 92.9% | 50.0% | 56.2% | 100.0% | 0.0% | 18.2% | 35.38 | 245 | 0.00 |
| **JSON Only** | 100.0% | 100.0% | 56.2% | 62.5% | 100.0% | 50.0% | 20.0% | 36.57 | 252 | 0.00 |
| **Adaptive Router** | 92.9% | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |

## Axis: Parsing Mode

| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Whole-Page** | 92.9% | 100.0% | 43.8% | 50.0% | 66.7% | 0.0% | 50.0% | 16.56 | 104 | 0.00 |
| **Cropped (Layout)** | 92.9% | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |

## Axis: Chunking

| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Size** | 100.0% | 100.0% | 56.2% | 81.2% | 66.7% | 50.0% | 33.3% | 34.75 | 222 | 0.00 |
| **Structure-Aware** | 100.0% | 100.0% | 56.2% | 81.2% | 100.0% | 50.0% | 33.3% | 34.75 | 222 | 0.00 |
| **Multi-Vector (Parent-Child)** | 92.9% | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |

## Axis: Qa Mode

| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Text-Only RAG** | 92.9% | 92.9% | 50.0% | 75.0% | 100.0% | 0.0% | 28.6% | 34.75 | 222 | 0.00 |
| **Vision-Verified RAG** | 92.9% | 92.9% | 75.0% | 81.2% | 100.0% | 50.0% | 28.6% | 34.75 | 222 | 14.65 |

## Axis: Cross Lingual

| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Direct Multilingual** | 92.9% | 92.9% | 75.0% | 81.2% | 100.0% | 50.0% | 28.6% | 34.75 | 222 | 14.48 |
| **Hybrid Translate + Dense** | 92.9% | 92.9% | 75.0% | 81.2% | 100.0% | 50.0% | 28.6% | 34.75 | 222 | 14.68 |

## Cross-Lingual Highlight (Hindi Queries → English Docs)

| Strategy | Hindi Recall@3 | Hindi Accuracy | Overall Recall@3 | Overall Accuracy |
|---|---:|---:|---:|---:|
| **Direct Multilingual** | 100.0% | 66.7% | 92.9% | 75.0% |
| **Hybrid Translate + Dense** | 100.0% | 66.7% | 92.9% | 75.0% |
