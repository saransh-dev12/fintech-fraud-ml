# Master plan: three fintech-AI projects (aimed at an AI Engineering Intern role, fintech focus)

Goal: three industry-standard, genuinely working repos covering the JD themes:
fintech problems, prototyping ML models, project lifecycle from problem definition -> deployment -> evaluation.

## Ground rules (all repos)
1. Real, runnable code only. No numbers in any README/resume until produced by a command that is documented in the repo.
2. Every repo: `make setup | test | lint | run`, pinned deps, CI green, typed Python (3.11), ruff + pytest, Dockerfile, README with problem statement, architecture, how to reproduce, results (measured), limitations.
3. Reproducibility: fixed seeds, versioned configs, documented dataset source + licence. No secrets, no personal data committed.
4. Review gate: a different agent reviews each repo before it is made public. Nothing is pushed or made public without the owner's go-ahead.
5. Resume bullets are written from measured results only (see `docs/RESULTS.md` in each repo).

## Repo 1: fintech-fraud-ml (fraud/credit-risk modelling) - stack: Python, pandas, scikit-learn, XGBoost/LightGBM, PyTorch, MLflow, FastAPI, Docker
- M1 data + EDA (public dataset via OpenML/UCI, no login needed), leakage audit, time-aware split
- M2 baselines (dummy, logistic) -> gradient boosting -> PyTorch MLP; PR-AUC primary metric
- M3 imbalance handling, calibration, cost-based threshold; MLflow tracking
- M4 FastAPI scoring service + Dockerfile + contract tests; model card; error analysis

## Repo 2: filings-qa-rag (RAG over SEC filings with eval harness) - stack: Python, FastAPI, Postgres+pgvector, sentence-transformers, BM25, reranker, Docker
- M1 EDGAR ingestion (polite UA via SEC_USER_AGENT env var), parsing, chunking
- M2 pgvector + BM25 + hybrid retrieval + reranker
- M3 hand-labelled eval set (>=100 Qs, `eval/`), metrics recall@k / faithfulness / latency / cost; ablations
- M4 API + Docker + eval in CI + minimal UI

## Repo 3: fin-lora-extraction (LoRA fine-tune vs prompting baseline) - stack: Python, PyTorch, Hugging Face transformers/peft/datasets, MLflow
- M1 task + dataset (Financial PhraseBank or similar, licence noted), fixed splits
- M2 prompting baseline, metric harness
- M3 LoRA training script (runs on Colab/Kaggle GPU; CPU smoke test locally), tracked runs
- M4 comparison (accuracy/F1/latency/cost), error analysis, write-up

## Orchestration
- Builders: deepseek-v4.1-flash x2 (repos 1 and 3), claude-haiku-5-5 (repo 2). Reviewer: a separate agent per repo after M4.
- Orchestrator (this session) integrates, checks claims vs evidence, and prepares the resume.
