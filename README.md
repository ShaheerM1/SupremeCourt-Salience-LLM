# Salience – LLM

GenAI update of Clark, Lax & Rice, *Measuring the Political Salience of Supreme Court Cases*
(`docs/CLR_Salience_v8.pdf`). Local LLMs (via [Ollama](https://ollama.com)) read newspaper
articles (NYT, LA Times, Washington Post), identify the U.S. Supreme Court case(s) each article
covers, match them to the Supreme Court Database (SCDB), and assign a coverage stage
(early / argument / pending / decision). Results are evaluated against a human coder.

## Repository layout

```
├── sample_articles_by_newspaper.R               # draws 200-article samples per paper
├── salience_genai_audit_6.Rmd                   # v6  scale-up: gemma3:12b x prompt_4, phi4:14b x prompt_3
├── salience_genai_audit_7_false_positives.Rmd   # v7  false positives on coded-negative articles (run after v6)
├── salience_genai_audit_8_fp_case_present.Rmd   # v8  false positives on case-present articles
├── salience_v8_fp_case_present.py               # v8  Python companion (uses cached v6 outputs)
├── salience_genai_audit_9_evaluation.Rmd        # v9  evaluation vs coder
├── salience_genai_audit_10_article_case_level.Rmd  # v10 article- and case-level evaluation (latest)
├── data/
│   ├── SCDB_2025_01_caseCentered_Citation.csv   # Supreme Court Database (case-centred)
│   ├── {NYT,LAT,WaPo}_articles_with_id.csv      # 200-article samples with articleId
│   ├── coding_export_TC_2026-09-14.csv          # human coder validation data (ground truth)
│   ├── la-times-sample-coded.xlsx, sample_positive_scdb_*.csv   # early LA Times hand-coded sample
│   └── raw/                                     # full corpora (not tracked, see data/raw/README.md)
├── output/
│   ├── v6_* … v10_evaluation.xlsx               # current results
│   ├── llm_cache/                               # cached LLM answers (re-runs reuse these, no new calls)
│   └── archive/                                 # outputs from v1–v5 iterations
├── archive/                                     # superseded scripts (v1–v5, pipeline, simple)
└── docs/CLR_Salience_v8.pdf                     # reference paper
```

## Running

1. Install R packages: `tidyverse`, `httr2`, `jsonlite`, `openxlsx`, `readxl`, `lubridate`.
2. Install Ollama and start it (`ollama serve`); the notebooks pull `gemma3:12b` and `phi4:14b` if missing.
3. Open `salience-llm.Rproj` so the working directory is the repo root, then run a notebook.
   Start with `salience_genai_audit_10_article_case_level.Rmd` for the latest results.
   v7 reuses objects from v6, so run v6 first in the same session.

Cached answers in `output/llm_cache/` mean the results reproduce without new LLM calls.
Scripts in `archive/` are kept for the method history; they expect to be run from the repo root.

## Key result (v10)

See `output/v10_evaluation.xlsx` (tabs: `Column_Definitions`, `Summary`, per-article and per-case sheets).
