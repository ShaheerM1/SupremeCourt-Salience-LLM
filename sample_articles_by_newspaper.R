# Randomly sample 200 articles from each newspaper article CSV.
#
# Inputs, expected in the same folder as this script:
#   - Washington Post articles.csv
#   - NYT articles.csv
#   - LA Times articles.csv
#
# Outputs:
#   - Washington Post articles sample 200.csv
#   - NYT articles sample 200.csv
#   - LA Times articles sample 200.csv

set.seed(20260612)

sample_size <- 200

sample_article_csv <- function(input_path, output_path, n = sample_size) {
  articles <- read.csv(
    input_path,
    stringsAsFactors = FALSE,
    check.names = FALSE,
    fileEncoding = "UTF-8"
  )

  if (nrow(articles) < n) {
    stop(
      input_path, " has only ", nrow(articles),
      " rows, fewer than requested sample size of ", n, "."
    )
  }

  sampled_rows <- sample(seq_len(nrow(articles)), size = n, replace = FALSE)
  sampled_articles <- articles[sampled_rows, , drop = FALSE]

  write.csv(
    sampled_articles,
    output_path,
    row.names = FALSE,
    fileEncoding = "UTF-8"
  )

  message("Wrote ", nrow(sampled_articles), " rows to ", output_path)
}

sample_article_csv(
  input_path = "data/raw/Washington Post articles.csv",
  output_path = "data/Washington Post articles sample 200.csv"
)

sample_article_csv(
  input_path = "data/raw/NYT articles.csv",
  output_path = "data/NYT articles sample 200.csv"
)

sample_article_csv(
  input_path = "data/raw/LA Times articles.csv",
  output_path = "data/LA Times articles sample 200.csv"
)
