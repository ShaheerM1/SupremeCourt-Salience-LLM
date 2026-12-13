# Identify U.S. Supreme Court cases in the LA Times sample workbook.
#
# Required inputs, expected in this folder:
#   - SCDB_2025_01_caseCentered_Citation.csv
#   - Sample/la-times-sample-coded.xlsx
#
# Required R packages:
#   install.packages(c(
#     "readr", "readxl", "dplyr", "purrr", "tidyr", "httr2",
#     "jsonlite", "stringr", "lubridate"
#   ))
#
# Local Ollama defaults:
#   Sys.setenv(LOCAL_LLM_MODEL = "gpt-oss-20b-16k")
#   Sys.setenv(LOCAL_LLM_URL = "http://localhost:11434/api/chat")

library(readr)
library(readxl)
library(dplyr)
library(purrr)
library(tidyr)
library(httr2)
library(jsonlite)
library(stringr)
library(lubridate)

scdb_path <- "data/SCDB_2025_01_caseCentered_Citation.csv"
sample_workbook_path <- file.path("data", "la-times-sample-coded.xlsx")
output_path <- file.path("data", "sample_positive_scdb_identifications.csv")
validation_output_path <- file.path("data", "sample_positive_scdb_validation.csv")

ollama_url <- Sys.getenv("LOCAL_LLM_URL", unset = "http://localhost:11434/api/chat")
ollama_model <- Sys.getenv("LOCAL_LLM_MODEL", unset = "gpt-oss-20b-16k")
llm_timeout_seconds <- as.integer(Sys.getenv("LOCAL_LLM_TIMEOUT_SECONDS", unset = "300"))
max_article_chars <- as.integer(Sys.getenv("LOCAL_LLM_MAX_CHARS", unset = "12000"))
max_candidate_cases <- as.integer(Sys.getenv("MAX_CANDIDATE_CASES", unset = "250"))
candidate_batch_size <- as.integer(Sys.getenv("CANDIDATE_BATCH_SIZE", unset = "30"))
ollama_num_ctx <- as.integer(Sys.getenv("OLLAMA_NUM_CTX", unset = "16384"))

issue_area_lookup <- tibble(
  issueArea = 1:14,
  issue_area_name = c(
    "Criminal Procedure",
    "Civil Rights",
    "First Amendment",
    "Due Process",
    "Privacy",
    "Attorneys",
    "Unions",
    "Economic Activity",
    "Judicial Power",
    "Federalism",
    "Interstate Relations",
    "Federal Taxation",
    "Miscellaneous",
    "Private Action"
  )
)

parse_scdb_date <- function(x) {
  parse_date_time(
    as.character(x),
    orders = c("mdY", "ymd", "m/d/Y", "Y-m-d"),
    exact = FALSE,
    quiet = TRUE
  ) %>%
    as.Date()
}

drop_blank_rows <- function(df) {
  df %>%
    filter(if_any(everything(), ~ !(is.na(.x) | as.character(.x) == "")))
}

parse_json_object <- function(content) {
  if (is.null(content) || length(content) == 0 || is.na(content)) {
    stop("Local LLM returned empty content.")
  }
  content <- str_squish(content)
  if (identical(content, "")) {
    stop("Local LLM returned empty content.")
  }
  parsed <- tryCatch(fromJSON(content, simplifyDataFrame = TRUE), error = function(e) NULL)
  if (!is.null(parsed)) {
    return(parsed)
  }

  json_start <- regexpr("\\{", content)
  json_ends <- gregexpr("\\}", content)[[1]]
  json_end <- if (all(json_ends < 0)) -1 else max(json_ends)
  if (json_start[1] < 0 || json_end < json_start[1]) {
    stop("Local LLM did not return parseable JSON: ", substr(content, 1, 500))
  }

  fromJSON(substr(content, json_start[1], json_end), simplifyDataFrame = TRUE)
}

call_ollama_json <- function(system_prompt, user_prompt) {
  prompt_chars <- nchar(system_prompt) + nchar(user_prompt)
  req <- request(ollama_url) %>%
    req_headers("Content-Type" = "application/json") %>%
    req_timeout(llm_timeout_seconds) %>%
    req_body_json(list(
      model = ollama_model,
      stream = FALSE,
      format = "json",
      options = list(temperature = 0, num_ctx = ollama_num_ctx),
      messages = list(
        list(role = "system", content = system_prompt),
        list(role = "user", content = user_prompt)
      )
    ))

  resp <- req_perform(req)
  payload <- resp_body_json(resp, simplifyVector = FALSE)
  content <- payload$message$content %||% payload$response %||% NULL
  tryCatch(
    parse_json_object(content),
    error = function(e) {
      payload_preview <- substr(toJSON(payload, auto_unbox = TRUE, null = "null"), 1, 1200)
      stop(
        conditionMessage(e),
        " Prompt characters: ", prompt_chars,
        ". Ollama payload preview: ", payload_preview
      )
    }
  )
}

make_article_id <- function(article_row) {
  if ("articleId" %in% names(article_row) && !is.na(article_row[["articleId"]])) {
    return(as.character(article_row[["articleId"]]))
  }
  if ("ProQuest document ID" %in% names(article_row) && !is.na(article_row[["ProQuest document ID"]])) {
    return(as.character(article_row[["ProQuest document ID"]]))
  }
  paste0("sample_row_", article_row[["sample_row"]])
}

article_field <- function(article_row, field) {
  if (field %in% names(article_row) && !is.na(article_row[[field]])) {
    return(as.character(article_row[[field]]))
  }
  ""
}

article_context <- function(article_row) {
  text <- paste(
    paste("Headline:", article_field(article_row, "Headline")),
    paste("Publication date:", article_field(article_row, "Publication date")),
    paste("Subject:", article_field(article_row, "Subject")),
    paste("People:", article_field(article_row, "People")),
    paste("Abstract:", article_field(article_row, "Abstract")),
    paste("Full text:", article_field(article_row, "Full text")),
    sep = "\n"
  )

  str_squish(text) %>%
    substr(1, max_article_chars)
}

classify_article_issue_areas <- function(article_row) {
  article_text <- article_context(article_row)
  if (is.na(article_text) || article_text == "") {
    return(tibble(is_about_scotus_case = FALSE, issueArea = NA_integer_))
  }

  system_prompt <- paste(
    "You screen newspaper articles for U.S. Supreme Court case coverage.",
    "Return JSON only.",
    "Set is_about_scotus_case to true if the article is substantively about",
    "one or more U.S. Supreme Court cases, decisions, oral arguments, granted cases,",
    "or pending cases that the Supreme Court has agreed to hear.",
    "Select zero or more Supreme Court Database issueArea numeric codes that fit the case topic.",
    "Use this codebook:",
    paste(paste0(issue_area_lookup$issueArea, "=", issue_area_lookup$issue_area_name), collapse = "; "),
    "Schema: {\"is_about_scotus_case\": boolean, \"issue_areas\": [integer], \"reason\": string}"
  )

  user_prompt <- paste0(
    "Headline: ", article_row[["Headline"]], "\n",
    "Publication date: ", article_row[["Publication date"]], "\n\n",
    "Article text:\n", article_text
  )

  parsed <- call_ollama_json(system_prompt, user_prompt)
  issue_areas <- unique(na.omit(as.integer(parsed$issue_areas %||% integer())))
  if (length(issue_areas) == 0) {
    issue_areas <- NA_integer_
  }

  tibble(
    is_about_scotus_case = isTRUE(parsed$is_about_scotus_case),
    issueArea = issue_areas
  )
}

`%||%` <- function(x, y) {
  if (is.null(x)) y else x
}

candidate_cases_for_article <- function(article_row, scdb_cases) {
  pub_date <- parse_scdb_date(article_row[["Publication date"]])
  if (is.na(pub_date)) {
    stop("Could not parse Publication date for article ", make_article_id(article_row))
  }

  issue_screen <- tryCatch(
    classify_article_issue_areas(article_row),
    error = function(e) {
      warning(
        "Issue-area screening failed for article ",
        make_article_id(article_row),
        ": ",
        conditionMessage(e),
        ". Falling back to all issue areas in the date window."
      )
      tibble(is_about_scotus_case = TRUE, issueArea = NA_integer_)
    }
  )
  issue_areas <- unique(na.omit(issue_screen$issueArea))

  candidates <- scdb_cases %>%
    filter(
      (!is.na(dateDecision_parsed) & abs(as.integer(dateDecision_parsed - pub_date)) <= 365) |
        (!is.na(dateArgument_parsed) & abs(as.integer(dateArgument_parsed - pub_date)) <= 365)
    )

  # The issue-area screen is useful for ranking, but it should not veto a true
  # case when the first LLM call picks the wrong SCDB issue area.
  if (length(issue_areas) == 0 || !any(issue_screen$is_about_scotus_case)) {
    issue_areas <- sort(unique(na.omit(candidates$issueArea)))
  }

  candidates %>%
    mutate(
      days_from_decision = abs(as.integer(dateDecision_parsed - pub_date)),
      days_from_argument = abs(as.integer(dateArgument_parsed - pub_date)),
      nearest_case_date_distance = pmin(days_from_decision, days_from_argument, na.rm = TRUE),
      issue_area_rank = if_else(issueArea %in% issue_areas, 0L, 1L)
    ) %>%
    arrange(issue_area_rank, nearest_case_date_distance, caseId) %>%
    slice_head(n = max_candidate_cases)
}

identify_cases_from_candidates <- function(article_row, candidates) {
  if (nrow(candidates) == 0) {
    return(tibble())
  }

  candidate_json <- candidates %>%
    left_join(issue_area_lookup, by = "issueArea") %>%
    transmute(
      caseId,
      caseName,
      dateDecision = as.character(dateDecision),
      dateArgument = as.character(dateArgument),
      issueArea,
      issueAreaName = issue_area_name
    ) %>%
    toJSON(dataframe = "rows", auto_unbox = TRUE, na = "null")

  system_prompt <- paste(
    "You identify U.S. Supreme Court cases discussed in a newspaper article.",
    "Choose only from the candidate Supreme Court Database cases provided by the user.",
    "Return a case when the article clearly covers that case, including a decision,",
    "oral argument, grant of review, upcoming argument, or pending Supreme Court case.",
    "The article may identify a case by party names, a lower-court caption,",
    "a named litigant, the legal issue, or case-specific facts rather than the exact SCDB caption.",
    "Also return a pending case when the article's main policy discussion turns on",
    "the same case-specific question that the Supreme Court is about to resolve.",
    "If the article is not about any candidate case, return an empty cases array.",
    "Return JSON only.",
    "Schema: {\"cases\": [{\"caseId\": string, \"confidence\": number, \"evidence\": string}]}"
  )

  user_prompt <- paste0(
    "Article ID: ", make_article_id(article_row), "\n",
    "This is candidate batch ", unique(candidates$candidate_batch), ".\n\n",
    "Candidate SCDB cases as JSON, prefiltered to cases argued or decided",
    " within one year of the article date:\n",
    candidate_json, "\n\n",
    "Article:\n", article_context(article_row)
  )

  parsed <- call_ollama_json(system_prompt, user_prompt)
  cases <- parsed$cases %||% data.frame()
  if (nrow(as_tibble(cases)) == 0) {
    return(tibble())
  }

  as_tibble(cases) %>%
    mutate(caseId = as.character(caseId)) %>%
    inner_join(candidates, by = "caseId") %>%
    transmute(
      articleId = make_article_id(article_row),
      caseName,
      caseId,
      llm_confidence = as.numeric(confidence),
      llm_evidence = evidence
    ) %>%
    distinct(articleId, caseId, .keep_all = TRUE)
}

identify_cases_in_batches <- function(article_row, candidates) {
  if (nrow(candidates) == 0) {
    return(tibble())
  }

  candidates <- candidates %>%
    mutate(candidate_batch = ceiling(row_number() / candidate_batch_size))

  batch_results <- map_dfr(split(candidates, candidates$candidate_batch), function(candidate_batch) {
    message(
      "  Candidate batch ",
      unique(candidate_batch$candidate_batch),
      " of ",
      max(candidates$candidate_batch),
      " (",
      nrow(candidate_batch),
      " cases)"
    )

    tryCatch(
      identify_cases_from_candidates(article_row, candidate_batch),
      error = function(e) {
        warning(
          "Candidate batch ",
          unique(candidate_batch$candidate_batch),
          " failed for article ",
          make_article_id(article_row),
          ": ",
          conditionMessage(e)
        )
        tibble()
      }
    )
  })

  if (nrow(batch_results) == 0) {
    return(tibble())
  }

  batch_results %>%
    arrange(desc(llm_confidence)) %>%
    distinct(articleId, caseId, .keep_all = TRUE)
}

required_sample_cols <- c("Headline", "Full text", "Publication date")
required_scdb_cols <- c("caseId", "caseName", "dateDecision", "dateArgument", "issueArea")

scdb <- read_csv(scdb_path, show_col_types = FALSE, guess_max = 10000)
sample_data <- read_excel(sample_workbook_path, sheet = 1, .name_repair = "minimal") %>%
  drop_blank_rows() %>%
  mutate(sample_row = row_number())
validation_data <- read_excel(sample_workbook_path, sheet = 2, .name_repair = "minimal") %>%
  drop_blank_rows()

missing_sample_cols <- setdiff(required_sample_cols, names(sample_data))
missing_scdb_cols <- setdiff(required_scdb_cols, names(scdb))
if (length(missing_sample_cols) > 0) {
  stop("Sample input is missing columns: ", paste(missing_sample_cols, collapse = ", "))
}
if (length(missing_scdb_cols) > 0) {
  stop("SCDB input is missing columns: ", paste(missing_scdb_cols, collapse = ", "))
}

scdb_cases <- scdb %>%
  distinct(caseId, caseName, usCite, sctCite, dateDecision, dateArgument, issueArea) %>%
  mutate(
    dateDecision_parsed = parse_scdb_date(dateDecision),
    dateArgument_parsed = parse_scdb_date(dateArgument),
    issueArea = as.integer(issueArea)
  )

positive_identifications <- map_dfr(seq_len(nrow(sample_data)), function(i) {
  article_row <- sample_data[i, ]
  article_id <- make_article_id(article_row)
  message("[", i, "/", nrow(sample_data), "] Processing article ", article_id)

  tryCatch(
    {
      candidates <- candidate_cases_for_article(article_row, scdb_cases)
      identify_cases_in_batches(article_row, candidates)
    },
    error = function(e) {
      warning("Failed article ", article_id, ": ", conditionMessage(e))
      tibble()
    }
  )
})

if (nrow(positive_identifications) == 0) {
  positive_identifications <- tibble(
    articleId = character(),
    caseName = character(),
    caseId = character(),
    llm_confidence = numeric(),
    llm_evidence = character()
  )
}

write_csv(positive_identifications, output_path)

expected_pairs <- validation_data %>%
  transmute(
    articleId = as.character(articleId),
    caseId = as.character(caseId),
    expected_caseName = case
  )

predicted_pairs <- positive_identifications %>%
  transmute(
    articleId = as.character(articleId),
    caseId = as.character(caseId),
    predicted_caseName = caseName
  )

validation_results <- full_join(
  expected_pairs,
  predicted_pairs,
  by = c("articleId", "caseId")
) %>%
  mutate(
    validation_status = case_when(
      !is.na(expected_caseName) & !is.na(predicted_caseName) ~ "match",
      !is.na(expected_caseName) & is.na(predicted_caseName) ~ "missed_expected_case",
      is.na(expected_caseName) & !is.na(predicted_caseName) ~ "extra_predicted_case",
      TRUE ~ "unknown"
    )
  )

write_csv(validation_results, validation_output_path)

message("Wrote positive identifications to ", output_path)
message("Wrote validation comparison to ", validation_output_path)
