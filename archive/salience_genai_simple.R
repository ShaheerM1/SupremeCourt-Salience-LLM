###############################################################################
# salience_genai_simple.R
#
# Simplified GenAI update of Clark, Lax & Rice, "Measuring the Political
# Salience of Supreme Court Cases." Replaces their Perl/NER article-to-case
# matching with a local LLM (Ollama), and reproduces their coverage-stage
# rules and Stories_csn count table.
#
# This is a stripped-down version of salience_genai_pipeline.R: one LLM call
# per article instead of two, one output file instead of six, and no config
# system - just edit the SETTINGS block below. What that trades away is noted
# next to each cut, in case you want it back:
#   - No screening call: skipped the "is this even about a case?" pre-check
#     and just ask the identification question directly, allowing "no case"
#     as a normal answer. Roughly halves the number of LLM calls.
#   - No docket-number / citation matching in retrieval: candidates are
#     ranked by date proximity + shared words with the case name only. Good
#     enough for most articles; misses ones that ONLY cite a docket number.
#   - No wide pivoted output, no run manifest, no retry/backoff, no mock
#     backend for testing without Ollama. Just the long Stories_csn table.
#   - No curl fallback: requires the httr2 package (install.packages("httr2")
#     if you don't have it).
#
# QUICK START
#   setwd("~/Documents/University Data/Salience - LLM")
#   source("salience_genai_simple.R")     # edit N_ARTICLES below first
#
# EXPECTED INPUTS (same folder as this script):
#   SCDB_2025_01_caseCentered_Citation.csv
#   LA Times articles sample 200.csv, NYT articles sample 200.csv,
#   Washington Post articles sample 200.csv
#
# OUTPUT: Output/article_case_identifications.csv (one row per match, with
# stage) and Output/stories_by_case_stage_paper.csv (the Stories_csn table -
# case x stage x newspaper counts, the input to the paper's Poisson model).
###############################################################################

## ---------------------------------------------------------------------------
## SETTINGS - edit these
## ---------------------------------------------------------------------------

N_ARTICLES     <- 10                 # articles per newspaper. Use Inf for all.
OLLAMA_URL     <- "http://localhost:11434/api/chat"
OLLAMA_MODEL   <- "llama3.1:8b"      # must match a name from `ollama list`
DATE_WINDOW    <- 420                # days around the article date to search SCDB
MAX_CANDIDATES <- 40                 # candidate cases shown to the LLM per article
MIN_CONFIDENCE <- 0.5                # drop LLM matches below this confidence

PAPERS <- c(
  "LA Times"        = "data/LA Times articles sample 200.csv",
  "NY Times"         = "data/NYT articles sample 200.csv",
  "Washington Post" = "data/Washington Post articles sample 200.csv"
)

STAGES <- c("early", "argument", "pending", "decision")

## ---------------------------------------------------------------------------
## Setup
## ---------------------------------------------------------------------------

if (!requireNamespace("httr2", quietly = TRUE))
  stop("Missing package. Run: install.packages('httr2')")
if (!requireNamespace("jsonlite", quietly = TRUE))
  stop("Missing package. Run: install.packages('jsonlite')")
library(httr2); library(jsonlite)

dir.create("output", showWarnings = FALSE)
dir.create("output/llm_cache", showWarnings = FALSE, recursive = TRUE)
`%||%` <- function(x, y) if (is.null(x) || length(x) == 0 || (length(x) == 1 && is.na(x))) y else x

# read.csv() with check.names=FALSE so "Publication date" etc. keep their
# real names instead of becoming "Publication.date".
read_csv <- function(path, ...) read.csv(path, check.names = FALSE,
                                         colClasses = "character", ...)

digest_str <- function(x) {
  tf <- tempfile(); writeLines(x, tf, useBytes = TRUE)
  on.exit(unlink(tf)); unname(tools::md5sum(tf))
}

parse_date <- function(x) {
  x <- trimws(as.character(x))
  out <- as.Date(rep(NA, length(x)))
  for (fmt in c("%m/%d/%Y", "%Y-%m-%d", "%b %d, %Y")) {
    todo <- is.na(out) & nzchar(x)
    out[todo] <- suppressWarnings(as.Date(x[todo], format = fmt))
  }
  out
}

## ---------------------------------------------------------------------------
## SCDB: load cases + build a simple word list per case name for matching
## ---------------------------------------------------------------------------

STOPWORDS <- c("the","and","for","inc","llc","ltd","corp","corporation","co",
               "et","al","ex","rel","united","states","state","city","county",
               "department","commissioner","board","commission","district",
               "attorney","general","secretary","director","governor")

case_words <- function(name) {
  w <- tolower(gsub("[^a-z ]", " ", tolower(name)))
  w <- unique(strsplit(trimws(gsub(" +", " ", w)), " ")[[1]])
  w[nchar(w) >= 4 & !(w %in% STOPWORDS)]
}

cat("Loading SCDB...\n")
scdb <- read_csv("data/SCDB_2025_01_caseCentered_Citation.csv")
scdb <- scdb[!duplicated(scdb$caseId), ]
scdb$dec_date <- parse_date(scdb$dateDecision)
# reargued cases: use the reargument date as the "real" argument date
scdb$arg_date <- parse_date(ifelse(nzchar(scdb$dateRearg), scdb$dateRearg, scdb$dateArgument))
scdb$words    <- lapply(scdb$caseName, case_words)
cat("  ", nrow(scdb), "cases loaded\n")

## ---------------------------------------------------------------------------
## Ollama call, with a simple on-disk cache (re-running costs nothing extra)
## ---------------------------------------------------------------------------

ask_llm <- function(system_prompt, user_prompt, cache_key) {
  cache_file <- file.path("output/llm_cache", paste0(cache_key, ".json"))
  if (file.exists(cache_file)) {
    cached <- tryCatch(fromJSON(cache_file, simplifyVector = TRUE), error = function(e) NULL)
    if (!is.null(cached)) return(cached)
  }

  resp <- request(OLLAMA_URL) |>
    req_body_json(list(
      model = OLLAMA_MODEL, stream = FALSE, format = "json",
      options = list(temperature = 0),
      messages = list(list(role = "system", content = system_prompt),
                      list(role = "user",   content = user_prompt))
    )) |>
    req_timeout(180) |>
    req_perform()

  content <- resp_body_json(resp)$message$content
  parsed <- fromJSON(content, simplifyVector = TRUE)
  write(toJSON(parsed, auto_unbox = TRUE, null = "null"), cache_file)
  parsed
}

# One cheap call up front: fail in seconds with a clear message instead of
# grinding through every article first.
cat("Checking Ollama at", OLLAMA_URL, "with model", OLLAMA_MODEL, "...\n")
preflight <- tryCatch(
  ask_llm('Reply with JSON only: {"ok": true}', "ping", "_preflight"),
  error = function(e) e
)
if (inherits(preflight, "error")) {
  stop("\nCan't reach Ollama / model '", OLLAMA_MODEL, "'.\n",
       "  error: ", conditionMessage(preflight), "\n",
       "Checks: is `ollama serve` running? Does `ollama list` show '",
       OLLAMA_MODEL, "'?\n", call. = FALSE)
}
cat("  OK\n")

## ---------------------------------------------------------------------------
## Candidate retrieval: date window, ranked by shared words with case name
## ---------------------------------------------------------------------------

find_candidates <- function(article_text, pub_date) {
  near <- scdb[
    (!is.na(scdb$dec_date) & abs(as.numeric(scdb$dec_date - pub_date)) <= DATE_WINDOW) |
    (!is.na(scdb$arg_date) & abs(as.numeric(scdb$arg_date - pub_date)) <= DATE_WINDOW), ]
  if (!nrow(near)) return(near)

  text_words <- unique(strsplit(gsub("[^a-z ]", " ", tolower(article_text)), " ")[[1]])
  near$hits <- vapply(near$words, function(w) sum(w %in% text_words), integer(1))
  near <- near[order(-near$hits), ]
  head(near, MAX_CANDIDATES)
}

## ---------------------------------------------------------------------------
## Ask the LLM which candidate (if any) the article is about
## ---------------------------------------------------------------------------

IDENTIFY_SYSTEM <- paste(
  "You identify which U.S. Supreme Court case, if any, a newspaper article",
  "covers. Choose ONLY from the candidate cases given by the user - never",
  "invent a caseId. If the article is not about any candidate case, return",
  "caseId: null. The article may name the case by party names, a lower-court",
  "caption, a single litigant, or just the legal question rather than the",
  "exact caption - match on substance.",
  'Schema: {"caseId": string or null, "confidence": number, "evidence": string}',
  sep = "\n"
)

identify_case <- function(article_text, candidates, cache_key) {
  if (!nrow(candidates)) return(NULL)
  cand_json <- toJSON(
    data.frame(caseId = candidates$caseId, caseName = candidates$caseName,
              dateArgument = format(candidates$arg_date),
              dateDecision = format(candidates$dec_date)),
    dataframe = "rows", auto_unbox = TRUE, na = "null")

  user <- paste0("Candidate cases:\n", cand_json, "\n\nArticle:\n",
                substr(article_text, 1, 10000))
  out <- tryCatch(ask_llm(IDENTIFY_SYSTEM, user, cache_key),
                  error = function(e) {warning(cache_key, ": ", conditionMessage(e)); NULL})
  if (is.null(out)) return(NULL)
  caseId <- out$caseId %||% NA
  if (is.null(caseId) || is.na(caseId) || !nzchar(as.character(caseId))) return(NULL)
  list(caseId = as.character(caseId),
      confidence = as.numeric(out$confidence %||% 0.5),
      evidence = as.character(out$evidence %||% ""))
}

## ---------------------------------------------------------------------------
## Coverage stage, from the paper's rules (article date vs argument/decision)
## ---------------------------------------------------------------------------

stage_for <- function(pub_date, arg_date, dec_date) {
  if (!is.na(dec_date) && pub_date > dec_date)
    return(if (as.numeric(pub_date - dec_date) <= 365) "decision" else NA)
  if (!is.na(arg_date) && abs(as.numeric(pub_date - arg_date)) <= 7) return("argument")
  if (!is.na(arg_date) && pub_date > arg_date + 7) return("pending")
  if (!is.na(dec_date) && as.numeric(dec_date - pub_date) <= 365) return("early")
  NA
}

## ---------------------------------------------------------------------------
## Main loop
## ---------------------------------------------------------------------------

rows <- list()
for (paper in names(PAPERS)) {
  path <- PAPERS[[paper]]
  if (!file.exists(path)) { warning("Skipping ", paper, ": ", path, " not found"); next }

  articles <- read_csv(path)
  articles <- head(articles, if (is.infinite(N_ARTICLES)) nrow(articles) else N_ARTICLES)
  cat("\n", paper, ": ", nrow(articles), " articles\n", sep = "")

  for (i in seq_len(nrow(articles))) {
    a <- articles[i, ]
    pub_date <- parse_date(a[["Publication date"]])
    if (is.na(pub_date)) next

    text <- paste(a[["Headline"]], a[["Abstract"]], a[["Full text"]])
    article_id <- paste0(substr(gsub(" ", "", paper), 1, 3), i)
    cat("  [", i, "/", nrow(articles), "] ", substr(a[["Headline"]], 1, 60), "\n", sep = "")

    candidates <- find_candidates(text, pub_date)
    match <- identify_case(text, candidates,
                           cache_key = paste0("id_", article_id, "_", digest_str(text)))
    if (is.null(match) || match$confidence < MIN_CONFIDENCE) next

    case <- scdb[scdb$caseId == match$caseId, ][1, ]
    stage <- stage_for(pub_date, case$arg_date, case$dec_date)
    if (is.na(stage)) next

    rows[[length(rows) + 1]] <- data.frame(
      newspaper = paper, article_id = article_id, pub_date = format(pub_date),
      headline = a[["Headline"]], caseId = case$caseId, caseName = case$caseName,
      stage = stage, confidence = match$confidence, evidence = match$evidence,
      stringsAsFactors = FALSE)
  }
}

identifications <- if (length(rows)) do.call(rbind, rows) else
  data.frame(newspaper = character(), article_id = character(), pub_date = character(),
            headline = character(), caseId = character(), caseName = character(),
            stage = character(), confidence = numeric(), evidence = character())

write.csv(identifications, "output/article_case_identifications.csv", row.names = FALSE)

## ---------------------------------------------------------------------------
## Aggregate to Stories_csn (case x stage x newspaper counts)
## ---------------------------------------------------------------------------

if (nrow(identifications)) {
  stories <- aggregate(list(n_stories = rep(1L, nrow(identifications))),
                       by = list(caseId = identifications$caseId,
                                caseName = identifications$caseName,
                                newspaper = identifications$newspaper,
                                stage = identifications$stage),
                       FUN = sum)
} else {
  stories <- data.frame(caseId = character(), caseName = character(),
                        newspaper = character(), stage = character(),
                        n_stories = integer())
}
write.csv(stories, "output/stories_by_case_stage_paper.csv", row.names = FALSE)

cat("\n---\n")
cat("Articles with a kept match:", nrow(identifications), "\n")
cat("Distinct cases identified :", length(unique(identifications$caseId)), "\n")
if (nrow(identifications)) print(table(identifications$stage))
cat("Output written to Output/\n")

