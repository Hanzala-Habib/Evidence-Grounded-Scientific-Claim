# Evidence-Grounded Scientific Claim Verification using Hybrid RAG

**A Retrieval-Augmented Generation pipeline for verifying scientific claims against research abstracts, with independent retrieval and reasoning evaluation.**

[![Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/hanzalahabib/evidence-grounded-scientific-claim-verification)
[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/status-baseline%20complete-brightgreen)]()

📄 **[Full project report (Word)](./report/SciFact_RAG_Claim_Verification_Report.docx)** — dataset details, architecture, retrieval results, end-to-end classification results, and full error-diagnostic write-up.

---

## Table of Contents

- [Overview](#overview)
- [Kaggle Notebook](#kaggle-notebook)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Results](#results)
- [Error Analysis](#error-analysis)
- [Recommendations](#recommendations--roadmap)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)
- [Repository Structure](#repository-structure)
- [Project Status](#project-status)

---

## Overview

This project builds and evaluates an end-to-end **Retrieval-Augmented Generation (RAG)** pipeline for scientific claim verification on the **SciFact** benchmark (Wadden et al., 2020) — 1,409 expert-written scientific claims paired with evidence-bearing research abstracts.

The pipeline combines **sparse (BM25)** and **dense (Sentence-Transformer)** retrieval, fused via **Reciprocal Rank Fusion**, sharpened with **cross-encoder re-ranking**, and handed to a **locally hosted open-source LLM (Qwen2.5-1.5B-Instruct)** for 3-way claim classification (`SUPPORTS` / `REFUTES` / `NOT_ENOUGH_INFO`) with structured JSON output and citation grounding.

The main contribution of this project isn't the headline accuracy number — it's **evaluating retrieval and reasoning as two independent stages**, which isolates *exactly* where the pipeline succeeds and where it fails, rather than reporting one blended score.

The full write-up — architecture rationale, complete metrics, and diagnostic error analysis — is in the [project report](./report/SciFact_RAG_Claim_Verification_Report.docx).

## Kaggle Notebook

The full retrieval + LLM pipeline was developed and run on Kaggle GPU (T4 x2).

📓 Notebook: **[kaggle.com/code/hanzalahabib/evidence-grounded-scientific-claim-verification](https://www.kaggle.com/code/hanzalahabib/evidence-grounded-scientific-claim-verification)**

## Problem Statement

Automated fact-checking of scientific claims is high-stakes: a system that confidently asserts an abstract supports or refutes a claim when it doesn't can propagate misinformation with the authority of a "verified" result. This makes **retrieval precision, reasoning faithfulness, and honest failure reporting** central design goals, not afterthoughts.

The task decomposes into two sequential sub-problems, each evaluated independently in this project:

1. **Retrieval** — given a claim, find the research abstract(s) containing the relevant evidence out of a large corpus.
2. **Reasoning** — given the claim and retrieved evidence, classify it as `SUPPORTS`, `REFUTES`, or `NOT_ENOUGH_INFO`, citing the exact sentences relied upon.

## Dataset

**SciFact** (Wadden et al., 2020) — expert-written scientific claims paired with evidence-containing research abstracts.

| Property | Value |
|---|---|
| Total expert-written claims | 1,409 |
| Evaluation subset used | 300 claims (SciFact dev set) |
| Label space | `SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO` |
| True label distribution (eval set) | SUPPORTS: 124 · NOT_ENOUGH_INFO: 112 · REFUTES: 64 |

## System Architecture

| Component | Model / Technique | Role |
|---|---|---|
| Sparse Retriever | BM25Okapi | Lexical matching on scientific terms & entity names |
| Dense Retriever | all-MiniLM-L6-v2 (Sentence-Transformers) | Semantic vector search over encoded abstracts |
| Hybrid Fusion | Reciprocal Rank Fusion (RRF) | Combines BM25 + dense candidate lists (top-20 each, k=60) |
| Re-Ranker | ms-marco-MiniLM-L-6-v2 (cross-encoder) | Re-ranks fused candidates → top-3 abstracts |
| LLM Reasoning | Qwen2.5-1.5B-Instruct (local inference) | Structured JSON verdict + cited evidence sentences |

**Why hybrid retrieval?** Scientific text has a well-known vocabulary-mismatch problem — a claim and its supporting evidence often describe the same concept with different wording. Fusing sparse and dense signals, then re-ranking with a cross-encoder, directly targets this mismatch.

**Why a local, open-source LLM?** Running Qwen2.5-1.5B-Instruct locally keeps the full reasoning pipeline inspectable and reproducible, and enabled a direct study of how a small open-source model handles domain-specific, schema-constrained classification — which turned out to be the most important finding of the project (see [Error Analysis](#error-analysis)).

## Results

### Retrieval Performance

| Metric | Score |
|---|---:|
| BM25-only Recall@3 | 0.9211 (92.11%) |
| **Hybrid + Reranker Recall@3** | **0.9474 (94.74%)** |

Hybrid retrieval + cross-encoder re-ranking improved Recall@3 by **+2.63 points** over BM25 alone — confirming the correct evidence was available to the LLM in ~19 out of 20 cases. **Retrieval was not the pipeline's bottleneck.**

### End-to-End Classification Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.3967 (39.67%) |
| Macro-F1 | 0.2729 |
| Avg. Faithfulness (Jaccard word-overlap) | 0.0651 |

### Class-Level Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| SUPPORTS | 0.78 | 0.06 | 0.11 | 124 |
| REFUTES | 0.30 | 0.11 | 0.16 | 64 |
| NOT_ENOUGH_INFO | 0.39 | 0.94 | 0.55 | 112 |
| **Macro Average** | **0.49** | **0.37** | **0.27** | **300** |

### Confusion Matrix

| True \ Predicted | SUPPORTS | REFUTES | NOT_ENOUGH_INFO |
|---|---:|---:|---:|
| **SUPPORTS** (n=124) | 7 | 11 | 106 |
| **REFUTES** (n=64) | 0 | 7 | 57 |
| **NOT_ENOUGH_INFO** (n=112) | 2 | 5 | 105 |

![Evaluation Charts](results/charts/report_evaluation_charts.png)

*Confusion matrix (left) and grounding faithfulness score distribution (right) across all 300 evaluated claims.*

## Error Analysis

Rather than reporting a single disappointing accuracy number, three specific failure modes were isolated and diagnosed:

1. **NEI over-prediction bias.** The model predicted `NOT_ENOUGH_INFO` on 268/300 claims (89.3%) — 94% recall on that class alone, versus 6% and 11% recall on `SUPPORTS` and `REFUTES`. This is a systematic prediction collapse: under a strict JSON-schema, no-outside-knowledge prompt, the 1.5B-parameter model defaults to the "safe" non-answer rather than committing to a verdict.
2. **Retrieval-reasoning disconnect.** 94.74% Recall@3 vs. 39.67% end-to-end accuracy on the *same* pipeline cleanly isolates the failure to the reasoning stage, not retrieval — meaning future effort should target the LLM/classification component specifically.
3. **Faithfulness metric bottleneck.** The low average faithfulness score (0.0651) is partly a metric artifact: exact Jaccard word-overlap penalizes the model whenever it paraphrases evidence rather than quoting it verbatim, even when the paraphrase is semantically accurate.

See the [full report](./report/SciFact_RAG_Claim_Verification_Report.docx) for the complete diagnostic write-up.

## Recommendations & Roadmap

| Area | Proposed Optimization |
|---|---|
| LLM Fine-Tuning | LoRA / QLoRA instruction fine-tuning on Qwen2.5-7B/14B using the SciFact training set |
| Prompt Engineering | Few-shot in-context learning with explicit SUPPORTS/REFUTES examples |
| Sentence-Level RAG | Pass fine-grained sentence-level evidence instead of full abstract blocks |
| Evaluator Metric | Replace exact Jaccard overlap with a neural NLI/ROUGE/BERTScore faithfulness metric |

## Limitations

- End-to-end accuracy (39.67%) and Macro-F1 (0.2729) are low in absolute terms, driven by severe `NOT_ENOUGH_INFO` over-prediction
- The faithfulness metric likely understates true grounding quality for paraphrased citations
- Evaluation was run on a 300-claim subset of the SciFact dev set, not the full 1,409-claim corpus
- No fine-tuning was applied to the LLM; all classification was zero-shot

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Qwen2.5-1.5B-Instruct
- Sentence-Transformers
- Rank-BM25
- Cross-Encoders
- Scikit-learn
- Pandas / Matplotlib
- Kaggle GPU (T4 x2)

## Repository Structure
scifact-rag-claim-verification/
├── notebooks/
│ └── evidence-grounded-scientific-claim-verification.ipynb
├── report/
│ └── SciFact_RAG_Claim_Verification_Report.docx
├── results/
│ ├── scifact_pipeline_results.csv # per-claim predictions, citations, faithfulness scores
│ └── charts/
│ └── report_evaluation_charts.png # confusion matrix + faithfulness distribution
└── README.md