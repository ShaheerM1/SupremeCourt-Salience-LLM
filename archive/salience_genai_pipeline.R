###############################################################################
# salience_genai_pipeline.R
#
# GenAI update of Clark, Lax & Rice, "Measuring the Political Salience of
# Supreme Court Cases."
#
# The 2014 paper matched newspaper articles to SCDB cases with Perl + Stanford
# NER + a docket/case-name dictionary, sorted each matched article into one of
# four coverage stages (certiorari/early, oral argument, pending, decision),
# and fed the resulting case x stage x newspaper story counts into the Poisson
# latent-variable model.
#
# This script replaces the dictionary/NER matching step with a local LLM
# (Ollama) while keeping everything downstream identical, and produces the
# Stories_csn count table the measurement model consumes.
#
# Pipeline per article:
#   1. SCREEN      - LLM: is this article substantively about a SCOTUS case?
#                    Which SCDB issue areas? Which parties / dockets / citations
#                    does it name?
#   2. RETRIEVE    - Deterministic scoring over SCDB: date window around the
#                    publication date, plus party-token, docket-number, U.S.
#                    citation and issue-area evidence. Top-K candidates only.
#   3. ADJUDICATE  - LLM: pick the case(s) actually covered, from the candidate
#                    list only, with confidence + verbatim evidence.
#   4. STAGE       - Deterministic, from the paper's rules: article date vs.
#                    SCDB argument (or reargument) and decision dates.
#   5. AGGREGATE   - Stories_csn: counts by case x stage x newspaper (+ term).
#   6. VALIDATE    - Compare against hand-coded labels when they exist.
#
# ---------------------------------------------------------------------------
# QUICK START (small smoke test, ~15 articles per paper)
#
#   Sys.setenv(SALIENCE_N_ARTICLES = "5")          # per newspaper
#   Sys.setenv(SALIENCE_LLM_MODEL  = "gpt-oss-20b-16k")
#   source("salience_genai_pipeline.R")
#
# Test the plumbing with no LLM at all (fast, no Ollama needed):
#   Sys.setenv(SALIENCE_LLM_BACKEND = "mock"); source("salience_genai_pipeline.R")
#
# Score against the existing hand-coded LA Times labels (those labels index
# rows of Sample/la-times-sample-coded.csv, so that file has to be the input):
#   Sys.setenv(SALIENCE_PAPERS   = "LA Times",
#              SALIENCE_INPUT_LAT = "data/la-times-sample-coded.csv",
#              SALIENCE_N_ARTICLES = "10", SALIENCE_SAMPLE_MODE = "head")
#   source("salience_genai_pipeline.R")
#
# Then scale up by raising SALIENCE_N_ARTICLES, or set it to "0" for all rows,
# and point SALIENCE_INPUT_* at the full "<Paper> articles.csv" files.
#
# LLM calls are cached on disk under Output/llm_cache, so re-running after an
# interruption (or after changing only the downstream aggregation) is cheap.
#
# ---------------------------------------------------------------------------
# DEPENDENCIES: base R + jsonlite. httr2 is used if installed; otherwise the
# script falls back to the system `curl` binary. No tidyverse required.
#
# EXPECTED INPUTS (in the working directory):
#   SCDB_2025_01_caseCentered_Citation.csv
#   LA Times articles sample 200.csv
#   NYT articles sample 200.csv
#   Washington Post articles sample 200.csv
#   Sample/sample_positive_scdb_validation.csv          (optional)
#
# OUTPUTS (in Output/):
#   article_screening.csv              one row per article: screen decision
#   article_case_identifications.csv   one row per article-case pair + stage
#   stories_by_case_stage_paper.csv    Stories_csn, long -> model input
#   stories_matrix_wide.csv            same, one column per newspaper-stage
#   coverage_summary.csv               stage/newspaper totals (sanity check)
#   validation_vs_manual.csv           if hand labels are available
#   run_manifest.txt                   settings + timings for reproducibility
###############################################################################

invisible(suppressWarnings(try(Sys.setlocale("LC_TIME", "C"), silent = TRUE)))
options(stringsAsFactors = FALSE)

# Read a CSV without letting the session locale mangle it. `encoding=` marks
# the strings rather than re-encoding them, so this works whether R is running
# under a UTF-8 or a C locale; invalid bytes are then stripped explicitly.
read_csv_safe <- function(path, nrows = -1L) {
  df <- read.csv(path, check.names = FALSE, colClasses = "character",
                 encoding = "UTF-8", quote = "\"", comment.char = "",
                 na.strings = character(0), nrows = nrows)
  chr <- vapply(df, is.character, logical(1))
  df[chr] <- lapply(df[chr], function(x)
    iconv(x, from = "UTF-8", to = "UTF-8", sub = ""))
  names(df) <- sub("^\uFEFF", "", names(df))
  df
}

if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("Package 'jsonlite' is required: install.packages('jsonlite')")
}
library(jsonlite)

HAS_HTTR2 <- requireNamespace("httr2", quietly = TRUE)

## ---------------------------------------------------------------------------
## 0. Configuration
## ---------------------------------------------------------------------------

cfg_chr <- function(key, default) {
  v <- Sys.getenv(key, unset = NA_character_)
  if (is.na(v) || !nzchar(v)) default else v
}
cfg_int <- function(key, default) {
  v <- suppressWarnings(as.integer(cfg_chr(key, as.character(default))))
  if (is.na(v)) default else v
}
cfg_num <- function(key, default) {
  v <- suppressWarnings(as.numeric(cfg_chr(key, as.character(default))))
  if (is.na(v)) default else v
}
cfg_lgl <- function(key, default) {
  v <- tolower(cfg_chr(key, if (default) "true" else "false"))
  v %in% c("1", "true", "yes", "y", "t")
}

CONFIG <- list(
  scdb_path        = cfg_chr("SALIENCE_SCDB", "data/SCDB_2025_01_caseCentered_Citation.csv"),
  output_dir       = cfg_chr("SALIENCE_OUTPUT_DIR", "output"),
  cache_dir        = cfg_chr("SALIENCE_CACHE_DIR", file.path("output", "llm_cache")),
  validation_path  = cfg_chr("SALIENCE_VALIDATION",
                             file.path("data", "sample_positive_scdb_validation.csv")),

  # 0 = every row in the input file. Keep small while prototyping.
  n_articles       = cfg_int("SALIENCE_N_ARTICLES", 15),
  seed             = cfg_int("SALIENCE_SEED", 20260612),
  # "head" = first n rows (reproducible, matches the existing prototype's
  # article numbering); "random" = random subsample of the file.
  sample_mode      = cfg_chr("SALIENCE_SAMPLE_MODE", "head"),

  # LLM
  llm_backend      = cfg_chr("SALIENCE_LLM_BACKEND", "ollama"),   # ollama | mock
  llm_url          = cfg_chr("SALIENCE_LLM_URL", "http://localhost:11434/api/chat"),
  llm_model        = cfg_chr("SALIENCE_LLM_MODEL", "gpt-oss-20b-16k"),
  llm_timeout      = cfg_int("SALIENCE_LLM_TIMEOUT", 300),
  llm_num_ctx      = cfg_int("SALIENCE_LLM_NUM_CTX", 16384),
  llm_temperature  = cfg_num("SALIENCE_LLM_TEMPERATURE", 0),
  llm_retries      = cfg_int("SALIENCE_LLM_RETRIES", 2),
  use_cache        = cfg_lgl("SALIENCE_USE_CACHE", TRUE),

  # Article text sent to the model
  max_article_chars = cfg_int("SALIENCE_MAX_CHARS", 12000),

  # Retrieval
  date_window_days  = cfg_int("SALIENCE_DATE_WINDOW", 420),
  max_candidates    = cfg_int("SALIENCE_MAX_CANDIDATES", 60),
  candidate_batch   = cfg_int("SALIENCE_CANDIDATE_BATCH", 20),
  min_confidence    = cfg_num("SALIENCE_MIN_CONFIDENCE", 0.5),

  # Aggregation
  include_zero_counts = cfg_lgl("SALIENCE_ZERO_COUNTS", FALSE),
  drop_decision_stage = cfg_lgl("SALIENCE_DROP_DECISION_STAGE", FALSE)
)

# newspaper label -> input csv. Override any of these with env vars.
NEWSPAPERS <- c(
  "LA Times"       = cfg_chr("SALIENCE_INPUT_LAT", "data/LA Times articles sample 200.csv"),
  "NY Times"       = cfg_chr("SALIENCE_INPUT_NYT", "data/NYT articles sample 200.csv"),
  "Washington Post"= cfg_chr("SALIENCE_INPUT_WP",  "data/Washington Post articles sample 200.csv")
)

# Restrict the run to a subset of papers, e.g. SALIENCE_PAPERS="LA Times".
papers_selected <- trimws(strsplit(cfg_chr("SALIENCE_PAPERS", ""), ",")[[1]])
papers_selected <- papers_selected[nzchar(papers_selected)]
if (length(papers_selected)) {
  unknown <- setdiff(papers_selected, names(NEWSPAPERS))
  if (length(unknown))
    stop("SALIENCE_PAPERS names unknown newspaper(s): ", paste(unknown, collapse = ", "),
         ". Valid: ", paste(names(NEWSPAPERS), collapse = ", "))
  NEWSPAPERS <- NEWSPAPERS[papers_selected]
}

dir.create(CONFIG$output_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(CONFIG$cache_dir,  showWarnings = FALSE, recursive = TRUE)

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0) y else x

log_msg <- function(...) {
  cat(format(Sys.time(), "[%H:%M:%S] "), ..., "\n", sep = "")
  flush.console()
}

## ---------------------------------------------------------------------------
## 1. SCDB codebook + case index
## ---------------------------------------------------------------------------

ISSUE_AREAS <- data.frame(
  issueArea = 1:14,
  issue_area_name = c(
    "Criminal Procedure", "Civil Rights", "First Amendment", "Due Process",
    "Privacy", "Attorneys", "Unions", "Economic Activity", "Judicial Power",
    "Federalism", "Interstate Relations", "Federal Taxation", "Miscellaneous",
    "Private Action"
  )
)

parse_flex_date <- function(x) {
  x <- trimws(as.character(x))
  out <- as.Date(rep(NA, length(x)), origin = "1970-01-01")
  fmts <- c("%m/%d/%Y", "%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%m/%d/%y")
  for (f in fmts) {
    todo <- is.na(out) & !is.na(x) & nzchar(x)
    if (!any(todo)) break
    out[todo] <- suppressWarnings(as.Date(x[todo], format = f))
  }
  out
}

# Tokens from an SCDB case name that are worth looking for in article text.
NAME_STOPWORDS <- c(
  "the", "and", "for", "inc", "llc", "ltd", "corp", "corporation", "company",
  "co", "et", "al", "ex", "rel", "vs", "versus", "united", "states", "state",
  "city", "county", "department", "dept", "commissioner", "secretary",
  "director", "board", "commission", "association", "assn", "district",
  "federal", "bureau", "office", "agency", "petitioner", "respondent",
  "administrator", "attorney", "general", "trustee", "estate", "partnership",
  "brothers", "group", "holdings", "national", "international", "america",
  "american", "bank", "insurance", "industries", "systems", "services",
  "products", "trust", "union", "local", "school", "university", "hospital",
  "authority", "council", "committee", "institute", "foundation", "center",
  "doing", "business", "others", "individually", "behalf", "successor",
  "interest", "aka", "dba", "sheriff", "warden", "superintendent", "governor",
  "mayor", "president", "acting", "former", "government", "usa", "us"
)

normalize_text <- function(x) {
  x <- tolower(as.character(x))
  x <- gsub("[^a-z0-9 .-]", " ", x)
  gsub("[[:space:]]+", " ", trimws(x))
}

case_name_tokens <- function(case_name) {
  s <- tolower(case_name)
  s <- gsub("\\bv\\.\\b|\\bvs\\.\\b|\\bversus\\b", " ", s)
  s <- gsub("[^a-z ]", " ", s)
  toks <- unique(strsplit(trimws(gsub("[[:space:]]+", " ", s)), " ")[[1]])
  toks <- toks[nchar(toks) >= 4 & !(toks %in% NAME_STOPWORDS)]
  toks
}

log_msg("Loading SCDB from ", CONFIG$scdb_path)
if (!file.exists(CONFIG$scdb_path)) stop("SCDB file not found: ", CONFIG$scdb_path)

scdb_raw <- read_csv_safe(CONFIG$scdb_path)

req_scdb <- c("caseId", "caseName", "dateDecision", "dateArgument", "issueArea",
              "term", "docket", "usCite")
missing_scdb <- setdiff(req_scdb, names(scdb_raw))
if (length(missing_scdb)) stop("SCDB is missing columns: ", paste(missing_scdb, collapse = ", "))

scdb <- scdb_raw[!duplicated(scdb_raw$caseId),
                 c("caseId", "caseName", "docket", "term", "usCite", "sctCite",
                   "dateArgument", "dateRearg", "dateDecision", "issueArea")]
scdb$date_decision <- parse_flex_date(scdb$dateDecision)
scdb$date_argument <- parse_flex_date(scdb$dateArgument)
scdb$date_rearg    <- parse_flex_date(scdb$dateRearg)
# Reargument supersedes the original argument for staging purposes.
scdb$date_arg_eff  <- as.Date(ifelse(is.na(scdb$date_rearg), scdb$date_argument,
                                     scdb$date_rearg), origin = "1970-01-01")
scdb$issueArea     <- suppressWarnings(as.integer(scdb$issueArea))
scdb$term          <- suppressWarnings(as.integer(scdb$term))
scdb <- merge(scdb, ISSUE_AREAS, by = "issueArea", all.x = TRUE)
scdb$name_tokens   <- lapply(scdb$caseName, case_name_tokens)
scdb$usCite_norm   <- normalize_text(scdb$usCite)

log_msg("SCDB cases: ", nrow(scdb), " (terms ", min(scdb$term, na.rm = TRUE),
        "-", max(scdb$term, na.rm = TRUE), ")")

## ---------------------------------------------------------------------------
## 2. Article loading
## ---------------------------------------------------------------------------

ARTICLE_FIELDS <- c("Headline", "Publication date", "Full text", "Abstract",
                    "Subject", "People", "Section", "Pages", "Author",
                    "ProQuest document ID", "Document URL")

load_articles <- function(paper, path) {
  if (!file.exists(path)) {
    warning("Input not found, skipping ", paper, ": ", path)
    return(NULL)
  }
  # When taking the first n rows, stop reading there - the full-run article
  # files are hundreds of MB.
  nr <- if (CONFIG$n_articles > 0 && identical(CONFIG$sample_mode, "head"))
          CONFIG$n_articles + 50L else -1L
  df <- read_csv_safe(path, nrows = nr)
  for (f in ARTICLE_FIELDS) if (!f %in% names(df)) df[[f]] <- ""
  df[is.na(df)] <- ""

  # drop fully blank rows
  keep <- apply(df[, c("Headline", "Full text", "Abstract")], 1,
                function(r) any(nzchar(trimws(r))))
  df <- df[keep, , drop = FALSE]
  df$source_row <- seq_len(nrow(df))

  if (CONFIG$n_articles > 0 && nrow(df) > CONFIG$n_articles) {
    if (identical(CONFIG$sample_mode, "random")) {
      set.seed(CONFIG$seed)
      df <- df[sort(sample(seq_len(nrow(df)), CONFIG$n_articles)), , drop = FALSE]
    } else {
      df <- df[seq_len(CONFIG$n_articles), , drop = FALSE]
    }
  }

  pq <- trimws(df[["ProQuest document ID"]])
  df$newspaper  <- paper
  df$article_id <- ifelse(nzchar(pq), pq, paste0("row", df$source_row))
  df$article_uid <- paste0(abbreviate(gsub(" ", "", paper), 3), ":", df$article_id)
  df$pub_date   <- parse_flex_date(df[["Publication date"]])
  df[, c("article_uid", "article_id", "newspaper", "source_row", "pub_date",
         ARTICLE_FIELDS)]
}

articles <- do.call(rbind, lapply(names(NEWSPAPERS), function(p)
  load_articles(p, NEWSPAPERS[[p]])))

if (is.null(articles) || !nrow(articles)) stop("No articles loaded.")
bad_date <- is.na(articles$pub_date)
if (any(bad_date)) {
  warning(sum(bad_date), " article(s) had an unparseable Publication date and ",
          "were dropped.")
  articles <- articles[!bad_date, , drop = FALSE]
}
log_msg("Articles loaded: ", nrow(articles), " across ",
        length(unique(articles$newspaper)), " newspapers")

article_context <- function(a, max_chars = CONFIG$max_article_chars) {
  txt <- paste(
    paste("Headline:", a[["Headline"]]),
    paste("Newspaper:", a[["newspaper"]]),
    paste("Publication date:", a[["Publication date"]]),
    paste("Section:", a[["Section"]]),
    paste("Subject:", a[["Subject"]]),
    paste("People:", a[["People"]]),
    paste("Abstract:", a[["Abstract"]]),
    paste("Full text:", a[["Full text"]]),
    sep = "\n"
  )
  txt <- gsub("[[:space:]]+", " ", trimws(txt))
  substr(txt, 1, max_chars)
}

## ---------------------------------------------------------------------------
## 3. LLM plumbing (Ollama chat, JSON mode, on-disk cache)
## ---------------------------------------------------------------------------

cache_key <- function(...) {
  tf <- tempfile()
  writeLines(paste(CONFIG$llm_model, ..., sep = ""), tf, useBytes = TRUE)
  k <- unname(tools::md5sum(tf))
  unlink(tf)
  k
}

extract_json <- function(txt) {
  if (is.null(txt) || !length(txt) || is.na(txt)) stop("Empty LLM response.")
  txt <- trimws(txt)
  if (!nzchar(txt)) stop("Empty LLM response.")
  out <- tryCatch(fromJSON(txt, simplifyVector = TRUE), error = function(e) NULL)
  if (!is.null(out)) return(out)
  # tolerate prose or fenced code around the object
  txt2 <- gsub("^```[a-z]*|```$", "", txt)
  st <- regexpr("\\{", txt2)
  ends <- gregexpr("\\}", txt2)[[1]]
  if (st[1] < 0 || all(ends < 0)) stop("No JSON object in response: ", substr(txt, 1, 300))
  fromJSON(substr(txt2, st[1], max(ends)), simplifyVector = TRUE)
}

ollama_post <- function(body_json) {
  if (HAS_HTTR2) {
    resp <- httr2::request(CONFIG$llm_url)
    resp <- httr2::req_headers(resp, "Content-Type" = "application/json")
    resp <- httr2::req_timeout(resp, CONFIG$llm_timeout)
    resp <- httr2::req_body_raw(resp, body_json, type = "application/json")
    r <- httr2::req_perform(resp)
    return(httr2::resp_body_string(r))
  }
  # fallback: system curl.
  # NOTE: system2() on this platform builds a single "cmd arg arg ..." string
  # and runs it through /bin/sh -c (confirmed empirically: shell metacharacters
  # in unquoted args, e.g. $(...) and *, get expanded). Any argument containing
  # a space - the header value, the URL if it ever had one - MUST be shQuote()d
  # or the shell will re-split it into extra bare words, which curl then
  # misreads as stray URLs (this produced the silent "0 cache files written"
  # failure: every call errored, and the per-article tryCatch downgraded each
  # error to a warning, so the run looked like it was progressing normally).
  tf <- tempfile(fileext = ".json")
  writeLines(body_json, tf, useBytes = TRUE)
  on.exit(unlink(tf), add = TRUE)
  err <- tempfile()
  on.exit(unlink(err), add = TRUE)
  out <- suppressWarnings(system2(
    "curl",
    c("-sS", "--fail-with-body", "--max-time", as.character(CONFIG$llm_timeout),
      "-H", shQuote("Content-Type: application/json"),
      "--data-binary", shQuote(paste0("@", tf)), shQuote(CONFIG$llm_url)),
    stdout = TRUE, stderr = err
  ))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0) {
    msg <- tryCatch(paste(readLines(err, warn = FALSE), collapse = " "),
                    error = function(e) "")
    stop("curl exited ", status, if (nzchar(msg)) paste0(": ", msg) else "")
  }
  paste(out, collapse = "")
}

# Fail fast: one cheap call before processing 45 articles, so a dead Ollama or
# a wrong model name is reported in seconds instead of being swallowed by the
# per-article warning handlers.
preflight_llm <- function() {
  if (identical(CONFIG$llm_backend, "mock")) return(invisible(TRUE))
  log_msg("Preflight: contacting ", CONFIG$llm_url, " (model ", CONFIG$llm_model, ")")
  body <- toJSON(list(
    model = CONFIG$llm_model, stream = FALSE, format = "json",
    options = list(temperature = 0, num_ctx = 512),
    messages = list(
      list(role = "system", content = 'Reply with JSON only: {"ok": true}'),
      list(role = "user",   content = "ping"))
  ), auto_unbox = TRUE)

  raw <- tryCatch(ollama_post(body), error = function(e) e)
  if (inherits(raw, "error")) {
    stop("\n\nCannot reach the local LLM.\n",
         "  url        : ", CONFIG$llm_url, "\n",
         "  model      : ", CONFIG$llm_model, "\n",
         "  http client: ", if (HAS_HTTR2) "httr2" else "system curl", "\n",
         "  error      : ", conditionMessage(raw), "\n\n",
         "Checks:\n",
         "  1. Is the server up?      ollama serve\n",
         "  2. Is the model present?  ollama list\n",
         "     (set SALIENCE_LLM_MODEL to a name from that list)\n",
         "  3. Test the plumbing without any LLM:\n",
         "     Sys.setenv(SALIENCE_LLM_BACKEND = 'mock'); source('salience_genai_pipeline.R')\n",
         call. = FALSE)
  }
  payload <- tryCatch(fromJSON(raw, simplifyVector = FALSE),
                      error = function(e) NULL)
  if (is.null(payload) || !is.null(payload$error)) {
    stop("\n\nThe LLM server answered but rejected the request.\n",
         "  model : ", CONFIG$llm_model, "\n",
         "  reply : ", substr(raw, 1, 400), "\n\n",
         "A wrong model name is the usual cause - run `ollama list` and set\n",
         "SALIENCE_LLM_MODEL to one of the names shown.\n", call. = FALSE)
  }
  log_msg("Preflight OK.")
  invisible(TRUE)
}

# Circuit breaker: if the model stops answering mid-run, abort loudly rather
# than grinding through the remaining articles producing empty output.
LLM_STATS <- new.env(parent = emptyenv())
LLM_STATS$ok <- 0L
LLM_STATS$failed <- 0L
LLM_STATS$consecutive_failures <- 0L
MAX_CONSECUTIVE_FAILURES <- cfg_int("SALIENCE_MAX_CONSEC_FAILURES", 6)

MOCK_HANDLER <- NULL  # set when llm_backend == "mock"

llm_json <- function(system_prompt, user_prompt, tag = "call") {
  if (identical(CONFIG$llm_backend, "mock")) {
    return(MOCK_HANDLER(system_prompt, user_prompt, tag))
  }

  key <- cache_key(tag, system_prompt, user_prompt)
  cache_file <- file.path(CONFIG$cache_dir, paste0(tag, "_", key, ".json"))
  if (CONFIG$use_cache && file.exists(cache_file)) {
    cached <- tryCatch(fromJSON(cache_file, simplifyVector = TRUE),
                       error = function(e) NULL)
    if (!is.null(cached)) return(cached)
  }

  body <- toJSON(list(
    model = CONFIG$llm_model,
    stream = FALSE,
    format = "json",
    options = list(temperature = CONFIG$llm_temperature,
                   num_ctx = CONFIG$llm_num_ctx),
    messages = list(
      list(role = "system", content = system_prompt),
      list(role = "user",   content = user_prompt)
    )
  ), auto_unbox = TRUE)

  last_err <- NULL
  for (attempt in seq_len(CONFIG$llm_retries + 1)) {
    parsed <- tryCatch({
      raw <- ollama_post(body)
      payload <- fromJSON(raw, simplifyVector = FALSE)
      content <- payload$message$content %||% payload$response %||% NULL
      extract_json(content)
    }, error = function(e) {
      last_err <<- conditionMessage(e)
      NULL
    })
    if (!is.null(parsed)) {
      if (CONFIG$use_cache) {
        try(write(toJSON(parsed, auto_unbox = TRUE, null = "null"), cache_file),
            silent = TRUE)
      }
      LLM_STATS$ok <- LLM_STATS$ok + 1L
      LLM_STATS$consecutive_failures <- 0L
      return(parsed)
    }
    Sys.sleep(min(2^(attempt - 1), 8))
  }

  LLM_STATS$failed <- LLM_STATS$failed + 1L
  LLM_STATS$consecutive_failures <- LLM_STATS$consecutive_failures + 1L
  if (LLM_STATS$consecutive_failures >= MAX_CONSECUTIVE_FAILURES) {
    stop("\n\nAborting: the last ", LLM_STATS$consecutive_failures,
         " LLM calls in a row all failed (most recent error: ",
         last_err %||% "unknown", ").\n",
         "This almost always means Ollama is unreachable or the model name is\n",
         "wrong, not that these particular articles are unusual - stopping now\n",
         "instead of grinding through the rest of the run producing empty output.\n",
         "Successful calls so far: ", LLM_STATS$ok, ". Rerun after fixing the\n",
         "connection; already-cached calls will be skipped.\n", call. = FALSE)
  }
  stop("LLM call '", tag, "' failed after ", CONFIG$llm_retries + 1,
       " attempts: ", last_err %||% "unknown error")
}

## ---------------------------------------------------------------------------
## 4. Step 1 - screen the article
## ---------------------------------------------------------------------------

SCREEN_SYSTEM <- paste(
  "You screen U.S. newspaper articles for coverage of United States Supreme Court cases.",
  "Return JSON only, no prose.",
  "",
  "Set is_about_scotus_case to true when the article substantively discusses one or more",
  "specific Supreme Court cases at ANY stage of the case's life: a petition or grant of",
  "certiorari, an upcoming or completed oral argument, a case pending decision, or a",
  "decision that has been handed down. Also set it true when the article's main policy",
  "discussion turns on the specific question a pending Supreme Court case will resolve.",
  "Set it to false for articles that only mention the Court in passing, cover",
  "confirmations or Court personnel with no specific case, or discuss lower-court",
  "litigation with no Supreme Court case involved.",
  "",
  "In case_mentions, list every distinct Supreme Court case the article refers to, even",
  "when the article names it loosely (a single party, a lower-court caption, a nickname,",
  "or just the legal question). Give the party names as written in the article.",
  "",
  "issue_areas uses the Supreme Court Database codebook:",
  paste(paste0(ISSUE_AREAS$issueArea, "=", ISSUE_AREAS$issue_area_name), collapse = "; "),
  "",
  "Schema:",
  '{"is_about_scotus_case": boolean,',
  ' "issue_areas": [integer],',
  ' "case_mentions": [{"party_a": string, "party_b": string, "docket": string,',
  '                    "us_citation": string, "question": string}],',
  ' "reason": string}',
  sep = "\n"
)

screen_article <- function(a) {
  ctx <- article_context(a)
  if (!nzchar(ctx)) {
    return(list(is_scotus = FALSE, issue_areas = integer(0),
                mentions = list(), reason = "empty article text", ok = TRUE))
  }
  user <- paste0(
    "Newspaper: ", a[["newspaper"]], "\n",
    "Publication date: ", a[["Publication date"]], "\n",
    "Headline: ", a[["Headline"]], "\n\n",
    "Article:\n", ctx
  )
  parsed <- tryCatch(llm_json(SCREEN_SYSTEM, user, tag = "screen"),
                     error = function(e) e)
  if (inherits(parsed, "error")) {
    warning("Screen failed for ", a[["article_uid"]], ": ", conditionMessage(parsed))
    # fail open: let retrieval + adjudication decide
    return(list(is_scotus = TRUE, issue_areas = integer(0), mentions = list(),
                reason = paste("screen error:", conditionMessage(parsed)), ok = FALSE))
  }

  ia <- suppressWarnings(as.integer(unlist(parsed$issue_areas %||% integer(0))))
  ia <- ia[!is.na(ia) & ia >= 1 & ia <= 14]

  mentions <- parsed$case_mentions %||% list()
  if (is.data.frame(mentions)) {
    mentions <- lapply(seq_len(nrow(mentions)), function(i) as.list(mentions[i, ]))
  }
  if (!is.list(mentions)) mentions <- list()

  list(
    is_scotus   = isTRUE(as.logical(parsed$is_about_scotus_case)[1]),
    issue_areas = unique(ia),
    mentions    = mentions,
    reason      = as.character(parsed$reason %||% "")[1],
    ok          = TRUE
  )
}

## ---------------------------------------------------------------------------
## 5. Step 2 - retrieve candidate SCDB cases (deterministic)
## ---------------------------------------------------------------------------

mention_strings <- function(mentions, field) {
  vals <- unlist(lapply(mentions, function(m) as.character(m[[field]] %||% "")))
  vals <- trimws(vals[!is.na(vals)])
  unique(vals[nzchar(vals) & tolower(vals) != "null"])
}

DOCKET_RE <- "\\b[0-9]{2}-[0-9]{1,5}\\b"

retrieve_candidates <- function(a, screen) {
  pub <- a$pub_date
  win <- CONFIG$date_window_days

  near <- (!is.na(scdb$date_decision) & abs(as.integer(scdb$date_decision - pub)) <= win) |
          (!is.na(scdb$date_arg_eff)  & abs(as.integer(scdb$date_arg_eff  - pub)) <= win)
  cand <- scdb[near, , drop = FALSE]
  if (!nrow(cand)) return(cand[0, , drop = FALSE])

  art_norm <- normalize_text(paste(a[["Headline"]], a[["Abstract"]],
                                   substr(a[["Full text"]], 1, 40000),
                                   a[["People"]], a[["Subject"]]))
  art_words <- unique(strsplit(art_norm, " ")[[1]])
  dockets_in_text <- unique(regmatches(art_norm, gregexpr(DOCKET_RE, art_norm))[[1]])
  dockets_claimed <- toupper(mention_strings(screen$mentions, "docket"))
  cites_claimed   <- normalize_text(mention_strings(screen$mentions, "us_citation"))
  party_claimed   <- normalize_text(c(mention_strings(screen$mentions, "party_a"),
                                      mention_strings(screen$mentions, "party_b")))
  party_tokens <- unique(unlist(strsplit(party_claimed, " ")))
  party_tokens <- party_tokens[nchar(party_tokens) >= 4 &
                                 !(party_tokens %in% NAME_STOPWORDS)]

  n <- nrow(cand)
  score       <- numeric(n)
  tok_hits    <- integer(n)
  why         <- character(n)

  cand_dockets <- toupper(trimws(cand$docket))

  for (i in seq_len(n)) {
    toks <- cand$name_tokens[[i]]
    hits <- if (length(toks)) sum(toks %in% art_words) else 0L
    tok_hits[i] <- hits
    s <- 3 * min(hits, 4)
    tags <- if (hits > 0) paste0("name_tokens=", hits) else character(0)

    # party names the model itself pulled out of the article
    if (length(party_tokens) && length(toks)) {
      ph <- sum(toks %in% party_tokens)
      if (ph > 0) {
        s <- s + 4 * min(ph, 3)
        tags <- c(tags, paste0("llm_party=", ph))
      }
    }
    # docket number
    dk <- cand_dockets[i]
    if (nzchar(dk) && grepl("-", dk, fixed = TRUE)) {
      if (tolower(dk) %in% dockets_in_text || dk %in% dockets_claimed) {
        s <- s + 10; tags <- c(tags, "docket")
      }
    }
    # U.S. citation
    if (nzchar(cand$usCite_norm[i])) {
      if (grepl(cand$usCite_norm[i], art_norm, fixed = TRUE) ||
          cand$usCite_norm[i] %in% cites_claimed) {
        s <- s + 10; tags <- c(tags, "uscite")
      }
    }
    # issue area agreement with the screen
    if (length(screen$issue_areas) && !is.na(cand$issueArea[i]) &&
        cand$issueArea[i] %in% screen$issue_areas) {
      s <- s + 2; tags <- c(tags, "issue_area")
    }
    why[i] <- paste(tags, collapse = "+")
    score[i] <- s
  }

  dd <- abs(as.integer(cand$date_decision - pub))
  da <- abs(as.integer(cand$date_arg_eff - pub))
  prox <- pmin(ifelse(is.na(dd), Inf, dd), ifelse(is.na(da), Inf, da))

  # Date proximity is only a tie-breaker. Cases with actual lexical evidence
  # (a shared party name, a docket number, a U.S. citation) are placed in a
  # first tier so that they can never be crowded out of the candidate list by
  # the many unrelated cases that merely happen to sit near the article date.
  cand$lexical_score    <- score
  cand$retrieval_score  <- score + pmax(0, 2 - prox / 200)
  cand$retrieval_reason <- ifelse(nzchar(why), why, "date_window")
  cand$date_proximity   <- prox
  cand$tier             <- ifelse(score > 0, 1L, 2L)

  ord <- order(cand$tier, -cand$retrieval_score, cand$date_proximity, cand$caseId)
  cand <- cand[ord, , drop = FALSE]
  head(cand, CONFIG$max_candidates)
}

## ---------------------------------------------------------------------------
## 6. Step 3 - adjudicate: which candidate case(s) is the article about?
## ---------------------------------------------------------------------------

ADJUDICATE_SYSTEM <- paste(
  "You identify which U.S. Supreme Court cases a newspaper article covers.",
  "Return JSON only, no prose.",
  "",
  "Choose ONLY from the candidate Supreme Court Database cases given by the user.",
  "Never invent a caseId. If none of the candidates is the case the article covers,",
  "return an empty cases array - that is a normal and expected answer.",
  "",
  "Return a case when the article clearly covers it at any stage: a grant of certiorari,",
  "an upcoming or past oral argument, a case pending decision, or the decision itself.",
  "The article may identify the case by party names, a lower-court caption, a single",
  "named litigant, a docket number, or by the legal question and case-specific facts",
  "rather than by the exact SCDB caption. Match on substance, not on string similarity.",
  "",
  "Do not return a case merely because its subject matter is topically similar to the",
  "article. There must be case-specific evidence in the article text.",
  "",
  "confidence is your probability from 0 to 1 that this article is about this case.",
  "evidence must be a short verbatim quote from the article that identifies the case.",
  "",
  'Schema: {"cases": [{"caseId": string, "confidence": number, "evidence": string}]}',
  sep = "\n"
)

adjudicate_batch <- function(a, cand_batch, batch_i, batch_n) {
  cj <- toJSON(data.frame(
    caseId        = cand_batch$caseId,
    caseName      = cand_batch$caseName,
    docket        = cand_batch$docket,
    term          = cand_batch$term,
    usCite        = cand_batch$usCite,
    dateArgument  = format(cand_batch$date_arg_eff),
    dateDecision  = format(cand_batch$date_decision),
    issueArea     = cand_batch$issue_area_name,
    stringsAsFactors = FALSE
  ), dataframe = "rows", auto_unbox = TRUE, na = "null")

  user <- paste0(
    "Article ID: ", a[["article_uid"]], "\n",
    "Newspaper: ", a[["newspaper"]], "\n",
    "Publication date: ", a[["Publication date"]], "\n",
    "Candidate batch ", batch_i, " of ", batch_n, ".\n\n",
    "Candidate SCDB cases (JSON):\n", cj, "\n\n",
    "Article:\n", article_context(a)
  )

  parsed <- llm_json(ADJUDICATE_SYSTEM, user, tag = "identify")
  cases <- parsed$cases %||% NULL
  if (is.null(cases)) return(NULL)
  if (!is.data.frame(cases)) {
    if (!length(cases)) return(NULL)
    cases <- do.call(rbind, lapply(cases, function(x) data.frame(
      caseId     = as.character(x$caseId %||% NA),
      confidence = suppressWarnings(as.numeric(x$confidence %||% NA)),
      evidence   = as.character(x$evidence %||% ""),
      stringsAsFactors = FALSE)))
  }
  if (is.null(cases) || !nrow(cases)) return(NULL)
  for (col in c("caseId", "confidence", "evidence"))
    if (!col %in% names(cases)) cases[[col]] <- NA
  data.frame(
    caseId     = as.character(cases$caseId),
    confidence = suppressWarnings(as.numeric(cases$confidence)),
    evidence   = as.character(cases$evidence),
    stringsAsFactors = FALSE
  )
}

identify_cases <- function(a, cand) {
  if (!nrow(cand)) return(NULL)
  batches <- split(seq_len(nrow(cand)),
                   ceiling(seq_len(nrow(cand)) / CONFIG$candidate_batch))
  res <- list()
  for (bi in seq_along(batches)) {
    rows <- batches[[bi]]
    out <- tryCatch(adjudicate_batch(a, cand[rows, , drop = FALSE], bi, length(batches)),
                    error = function(e) {
                      warning("Adjudication batch ", bi, " failed for ",
                              a[["article_uid"]], ": ", conditionMessage(e))
                      NULL
                    })
    if (!is.null(out)) res[[length(res) + 1]] <- out
  }
  if (!length(res)) return(NULL)
  out <- do.call(rbind, res)
  out <- out[!is.na(out$caseId) & out$caseId %in% cand$caseId, , drop = FALSE]
  if (!nrow(out)) return(NULL)
  out$confidence[is.na(out$confidence)] <- 0.5
  out <- out[order(-out$confidence), , drop = FALSE]
  out[!duplicated(out$caseId), , drop = FALSE]
}

## ---------------------------------------------------------------------------
## 7. Step 4 - coverage stage (paper's rules, deterministic)
## ---------------------------------------------------------------------------
# early     : before (argument - 7d), and not more than 1 year before decision
# argument  : within 7 days of oral (or re-)argument
# pending   : more than 7 days after argument, up to the decision date
# decision  : after the decision date, out to 1 year
# otherwise : outside the paper's coverage window -> excluded from counts

assign_stage <- function(pub_date, arg_date, dec_date) {
  n <- length(pub_date)
  out <- rep(NA_character_, n)
  for (i in seq_len(n)) {
    p <- pub_date[i]; ad <- arg_date[i]; dd <- dec_date[i]
    if (is.na(p)) { out[i] <- NA_character_; next }
    if (!is.na(dd) && p > dd) {
      out[i] <- if (as.integer(p - dd) <= 365) "decision" else "outside_window"
      next
    }
    if (!is.na(ad) && abs(as.integer(p - ad)) <= 7) { out[i] <- "argument"; next }
    if (!is.na(ad) && p > ad + 7) { out[i] <- "pending"; next }
    # before argument (or no argument on record and before the decision)
    ref <- if (!is.na(ad)) ad else dd
    if (is.na(ref)) { out[i] <- "outside_window"; next }
    within_year_of_decision <- !is.na(dd) && as.integer(dd - p) <= 365
    out[i] <- if (within_year_of_decision) "early" else "outside_window"
  }
  out
}

STAGES <- c("early", "argument", "pending", "decision")

## ---------------------------------------------------------------------------
## 8. Mock backend (plumbing test without Ollama)
## ---------------------------------------------------------------------------

MOCK_HANDLER <- function(system_prompt, user_prompt, tag) {
  if (identical(tag, "screen")) {
    return(list(is_about_scotus_case = TRUE, issue_areas = c(1L, 2L),
                case_mentions = list(), reason = "mock"))
  }
  ids <- regmatches(user_prompt, gregexpr('"caseId":"[^"]+"', user_prompt))[[1]]
  ids <- sub('^"caseId":"', "", sub('"$', "", ids))
  if (!length(ids)) return(list(cases = list()))
  list(cases = data.frame(caseId = ids[1], confidence = 0.8,
                          evidence = "mock evidence", stringsAsFactors = FALSE))
}

## ---------------------------------------------------------------------------
## 9. Main loop
## ---------------------------------------------------------------------------

t_start <- Sys.time()
log_msg("Backend: ", CONFIG$llm_backend, " | model: ", CONFIG$llm_model,
        " | HTTP: ", if (HAS_HTTR2) "httr2" else "system curl")

preflight_llm()

screen_rows <- vector("list", nrow(articles))
ident_rows  <- list()

for (i in seq_len(nrow(articles))) {
  a <- articles[i, ]
  log_msg("[", i, "/", nrow(articles), "] ", a$newspaper, " ", a$article_id,
          " (", format(a$pub_date), ")")

  scr <- screen_article(a)
  n_cand <- 0L; n_hits <- 0L

  if (scr$is_scotus) {
    cand <- retrieve_candidates(a, scr)
    n_cand <- nrow(cand)
    if (n_cand > 0) {
      hits <- identify_cases(a, cand)
      if (!is.null(hits) && nrow(hits)) {
        m <- merge(hits, cand[, c("caseId", "caseName", "term", "docket", "usCite",
                                  "issueArea", "issue_area_name", "date_arg_eff",
                                  "date_decision", "retrieval_score",
                                  "retrieval_reason", "tier")],
                   by = "caseId", all.x = TRUE)
        m$stage <- assign_stage(rep(a$pub_date, nrow(m)), m$date_arg_eff, m$date_decision)
        ident_rows[[length(ident_rows) + 1]] <- data.frame(
          article_uid = a$article_uid,
          article_id  = a$article_id,
          newspaper   = a$newspaper,
          pub_date    = format(a$pub_date),
          headline    = a$Headline,
          page        = a$Pages,
          caseId      = m$caseId,
          caseName    = m$caseName,
          term        = m$term,
          docket      = m$docket,
          usCite      = m$usCite,
          issueArea   = m$issueArea,
          issue_area_name = m$issue_area_name,
          dateArgument = format(m$date_arg_eff),
          dateDecision = format(m$date_decision),
          stage       = m$stage,
          llm_confidence = m$confidence,
          llm_evidence   = m$evidence,
          retrieval_score  = m$retrieval_score,
          retrieval_reason = m$retrieval_reason,
          retrieval_tier   = m$tier,
          stringsAsFactors = FALSE
        )
        n_hits <- nrow(m)
      }
    }
  }

  screen_rows[[i]] <- data.frame(
    article_uid = a$article_uid, article_id = a$article_id,
    newspaper = a$newspaper, pub_date = format(a$pub_date),
    headline = a$Headline,
    is_about_scotus_case = scr$is_scotus,
    n_candidates = n_cand, n_cases_identified = n_hits,
    screen_ok = scr$ok, screen_reason = scr$reason,
    stringsAsFactors = FALSE
  )
}

screening <- do.call(rbind, screen_rows)
identifications <- if (length(ident_rows)) do.call(rbind, ident_rows) else
  data.frame(article_uid = character(), article_id = character(),
             newspaper = character(), pub_date = character(),
             headline = character(), page = character(), caseId = character(),
             caseName = character(), term = integer(), docket = character(),
             usCite = character(), issueArea = integer(),
             issue_area_name = character(), dateArgument = character(),
             dateDecision = character(), stage = character(),
             llm_confidence = numeric(), llm_evidence = character(),
             retrieval_score = numeric(), retrieval_reason = character(),
             retrieval_tier = integer(), stringsAsFactors = FALSE)

if (nrow(identifications)) {
  identifications$kept <- !is.na(identifications$llm_confidence) &
    identifications$llm_confidence >= CONFIG$min_confidence &
    identifications$stage %in% STAGES
  identifications <- identifications[order(identifications$newspaper,
                                           identifications$pub_date,
                                           -identifications$llm_confidence), ]
} else {
  identifications$kept <- logical(0)
}

## ---------------------------------------------------------------------------
## 10. Step 5 - Stories_csn (case x stage x newspaper counts)
## ---------------------------------------------------------------------------

kept <- identifications[identifications$kept, , drop = FALSE]

if (CONFIG$drop_decision_stage && nrow(kept)) {
  kept <- kept[kept$stage != "decision", , drop = FALSE]
}

if (nrow(kept)) {
  agg <- aggregate(list(n_stories = rep(1L, nrow(kept))),
                   by = list(caseId = kept$caseId, stage = kept$stage,
                             newspaper = kept$newspaper),
                   FUN = sum)
} else {
  agg <- data.frame(caseId = character(), stage = character(),
                    newspaper = character(), n_stories = integer())
}

case_meta <- scdb[, c("caseId", "caseName", "term", "issueArea", "issue_area_name")]

if (CONFIG$include_zero_counts && nrow(agg)) {
  # full grid over every SCDB case decided in the terms the sample touches
  terms_seen <- sort(unique(case_meta$term[case_meta$caseId %in% agg$caseId]))
  universe <- case_meta$caseId[case_meta$term %in% terms_seen]
  grid <- expand.grid(caseId = universe, stage = STAGES,
                      newspaper = names(NEWSPAPERS),
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
} else {
  grid <- expand.grid(caseId = unique(agg$caseId), stage = STAGES,
                      newspaper = names(NEWSPAPERS),
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
}

stories <- merge(grid, agg, by = c("caseId", "stage", "newspaper"), all.x = TRUE)
stories$n_stories[is.na(stories$n_stories)] <- 0L
stories <- merge(stories, case_meta, by = "caseId", all.x = TRUE)
stories <- stories[order(stories$term, stories$caseId, stories$newspaper,
                         match(stories$stage, STAGES)), ]
stories <- stories[, c("caseId", "caseName", "term", "issueArea",
                       "issue_area_name", "newspaper", "stage", "n_stories")]

# wide version: one row per case, one column per newspaper x stage
if (nrow(stories)) {
  stories$col <- paste0(gsub(" ", "_", stories$newspaper), "_", stories$stage)
  wide <- reshape(stories[, c("caseId", "col", "n_stories")],
                  idvar = "caseId", timevar = "col", direction = "wide")
  names(wide) <- sub("^n_stories\\.", "", names(wide))
  wide[is.na(wide)] <- 0
  wide <- merge(case_meta, wide, by = "caseId")
  wide <- wide[order(wide$term, wide$caseId), ]
  stories$col <- NULL
} else {
  wide <- case_meta[0, ]
}

coverage_summary <- if (nrow(kept)) {
  s <- aggregate(list(n_stories = rep(1L, nrow(kept))),
                 by = list(newspaper = kept$newspaper, stage = kept$stage), FUN = sum)
  s[order(s$newspaper, match(s$stage, STAGES)), ]
} else data.frame(newspaper = character(), stage = character(), n_stories = integer())

## ---------------------------------------------------------------------------
## 11. Step 6 - validation against hand-coded labels (optional)
## ---------------------------------------------------------------------------

# The hand-coded labels number LA Times articles by their row position in
# Sample/la-times-sample-coded.csv (sheet 1 of la-times-sample-coded.xlsx).
# Validation is therefore only meaningful when that file is the LA Times input
# and rows are taken in order:
#   Sys.setenv(SALIENCE_INPUT_LAT = "data/la-times-sample-coded.csv")
#   Sys.setenv(SALIENCE_SAMPLE_MODE = "head")
validation <- NULL
validation_possible <- grepl("coded", basename(NEWSPAPERS[["LA Times"]]), ignore.case = TRUE) &&
  identical(CONFIG$sample_mode, "head")
if (!validation_possible && file.exists(CONFIG$validation_path)) {
  log_msg("Note: skipping validation - hand labels index rows of ",
          "data/la-times-sample-coded.csv. Set SALIENCE_INPUT_LAT to that ",
          "file (and SALIENCE_SAMPLE_MODE=head) to score against them.")
}
if (validation_possible && file.exists(CONFIG$validation_path)) {
  v <- read_csv_safe(CONFIG$validation_path)
  if (all(c("articleId", "caseId") %in% names(v))) {
    v <- v[nzchar(trimws(v$articleId)) & nzchar(trimws(v$caseId)), , drop = FALSE]
    v$expected_caseName <- if ("expected_caseName" %in% names(v)) v$expected_caseName
                           else if ("case" %in% names(v)) v$case else NA_character_
    # The hand-coded file numbers LA Times articles by row within that file.
    lat <- articles[articles$newspaper == "LA Times", , drop = FALSE]
    key <- data.frame(articleId = as.character(lat$source_row),
                      article_uid = lat$article_uid, stringsAsFactors = FALSE)
    v <- merge(v, key, by = "articleId", all.x = TRUE)
    v <- v[!is.na(v$article_uid), , drop = FALSE]

    pred <- kept[kept$newspaper == "LA Times",
                 c("article_uid", "caseId", "caseName", "llm_confidence", "stage")]
    names(pred) <- c("article_uid", "caseId", "predicted_caseName",
                     "llm_confidence", "stage")
    # only score articles that appear in the hand-coded set's coverage
    pred <- pred[pred$article_uid %in% key$article_uid, , drop = FALSE]

    validation <- merge(v[, c("article_uid", "articleId", "caseId", "expected_caseName")],
                        pred, by = c("article_uid", "caseId"), all = TRUE)
    validation$validation_status <- with(validation, ifelse(
      !is.na(expected_caseName) & !is.na(predicted_caseName), "match",
      ifelse(!is.na(expected_caseName), "missed_expected_case",
             "extra_predicted_case")))
    validation <- validation[order(validation$articleId, validation$caseId), ]
  }
}

## ---------------------------------------------------------------------------
## 12. Write outputs
## ---------------------------------------------------------------------------

out <- function(name) file.path(CONFIG$output_dir, name)

write.csv(screening,       out("article_screening.csv"),            row.names = FALSE)
write.csv(identifications, out("article_case_identifications.csv"), row.names = FALSE)
write.csv(stories,         out("stories_by_case_stage_paper.csv"),  row.names = FALSE)
write.csv(wide,            out("stories_matrix_wide.csv"),          row.names = FALSE)
write.csv(coverage_summary,out("coverage_summary.csv"),             row.names = FALSE)
if (!is.null(validation))
  write.csv(validation,    out("validation_vs_manual.csv"),         row.names = FALSE)

elapsed <- as.numeric(difftime(Sys.time(), t_start, units = "secs"))

manifest <- c(
  paste("run_time_utc:", format(Sys.time(), tz = "UTC", usetz = TRUE)),
  paste("elapsed_seconds:", round(elapsed, 1)),
  paste("R:", R.version.string),
  paste("backend:", CONFIG$llm_backend),
  paste("model:", CONFIG$llm_model),
  paste("llm_url:", CONFIG$llm_url),
  paste("num_ctx:", CONFIG$llm_num_ctx),
  paste("temperature:", CONFIG$llm_temperature),
  paste("scdb:", CONFIG$scdb_path, "(", nrow(scdb), "cases )"),
  paste("inputs:", paste(sprintf("%s=%s", names(NEWSPAPERS), NEWSPAPERS), collapse = "; ")),
  paste("n_articles_per_paper:", CONFIG$n_articles, "mode:", CONFIG$sample_mode),
  paste("date_window_days:", CONFIG$date_window_days),
  paste("max_candidates:", CONFIG$max_candidates,
        "batch:", CONFIG$candidate_batch),
  paste("min_confidence:", CONFIG$min_confidence),
  paste("drop_decision_stage:", CONFIG$drop_decision_stage),
  paste("articles_processed:", nrow(screening)),
  paste("articles_screened_positive:", sum(screening$is_about_scotus_case)),
  paste("article_case_pairs_returned:", nrow(identifications)),
  paste("article_case_pairs_kept:", sum(identifications$kept)),
  paste("distinct_cases:", length(unique(kept$caseId)))
)
writeLines(manifest, out("run_manifest.txt"))

## ---------------------------------------------------------------------------
## 13. Console summary
## ---------------------------------------------------------------------------

log_msg("---------------------------------------------------------------")
log_msg("Articles processed         : ", nrow(screening))
log_msg("Screened as SCOTUS coverage: ", sum(screening$is_about_scotus_case))
log_msg("Article-case pairs kept    : ", sum(identifications$kept),
        " (of ", nrow(identifications), " returned)")
log_msg("Distinct cases identified  : ", length(unique(kept$caseId)))
if (nrow(coverage_summary)) {
  log_msg("Stories by newspaper x stage:")
  print(coverage_summary, row.names = FALSE)
}
if (nrow(identifications)) {
  st <- table(factor(identifications$stage,
                     levels = c(STAGES, "outside_window")), useNA = "ifany")
  log_msg("Stage assignment (all returned pairs):")
  print(st)
}
if (!is.null(validation) && nrow(validation)) {
  log_msg("Validation vs hand-coded LA Times labels:")
  print(table(validation$validation_status))
  n_match <- sum(validation$validation_status == "match")
  n_exp   <- sum(!is.na(validation$expected_caseName))
  n_pred  <- sum(!is.na(validation$predicted_caseName))
  log_msg("  recall    = ", if (n_exp)  round(n_match / n_exp, 3)  else NA,
          "  (", n_match, "/", n_exp, ")")
  log_msg("  precision = ", if (n_pred) round(n_match / n_pred, 3) else NA,
          "  (", n_match, "/", n_pred, ")")
}
log_msg("Elapsed: ", round(elapsed, 1), "s. Outputs in ",
        normalizePath(CONFIG$output_dir, mustWork = FALSE))
log_msg("---------------------------------------------------------------")
