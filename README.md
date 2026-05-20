# Module 7 Week B — Summarization & Integrated Evaluation

This repository contains the Module 7 Week B integration task for summarization and integrated model evaluation. The task evaluates a pre-trained encoder-decoder summarization model on a tech / entertainment news corpus, computes ROUGE scores against reference summaries, and supports the final integrated evaluation report for Module 7.

## Summarization Model

The default summarization model used in this task is:

`sshleifer/distilbart-cnn-6-6`

This is a distilled BART encoder-decoder model from Hugging Face, designed for abstractive summarization. The model is loaded from Hugging Face Hub at runtime, so no model weights are committed to this repository. The helper function `get_summarizer_model_name()` also supports the `SUMM_MODEL_FOR_CI` environment variable, which allows the autograder to run smoke tests with a smaller substitute model.

## Dataset

The evaluation uses the Module 6 tech / entertainment news corpus. The article file contains 120 tech news articles:

`data/tech_news_articles.csv`

The reference summaries are stored in:

`data/tech_news_summaries_reference.csv`

The pipeline joins both files on `article_id`, summarizes each article, compares the predicted summary against the reference summary, and writes per-article ROUGE scores.

## How to Re-run the Evaluation

To run the full summarization evaluation, use:

```bash
make summarize# Module 7 Week B — Summarization & Integrated Evaluation

This repository contains the Module 7 Week B integration task for summarization and integrated model evaluation. The task evaluates a pre-trained encoder-decoder summarization model on a tech / entertainment news corpus, computes ROUGE scores against reference summaries, and supports the final integrated evaluation report for Module 7.

## Summarization Model

The default summarization model used in this task is:

`sshleifer/distilbart-cnn-6-6`

This is a distilled BART encoder-decoder model from Hugging Face, designed for abstractive summarization. The model is loaded from Hugging Face Hub at runtime, so no model weights are committed to this repository.

The helper function `get_summarizer_model_name()` also supports the `SUMM_MODEL_FOR_CI` environment variable. This allows the autograder to run smoke tests with a smaller substitute model without changing the code.

## Dataset

The evaluation uses the Module 6 tech / entertainment news corpus.

The article file contains 120 tech / entertainment news articles:

`data/tech_news_articles.csv`

The reference summaries are stored in:

`data/tech_news_summaries_reference.csv`

The pipeline joins both files on `article_id`, summarizes each article, compares the predicted summary against the reference summary, and writes per-article ROUGE scores.

## How to Re-run the Evaluation

To run the full summarization evaluation, use:

```bash
make summarize
```

If `make` is not available on Windows PowerShell, run the script directly:

```bash
python summarize.py
```

The full run produces:

- `summary_predictions.csv`
- `summary_metrics.json`

## Current Results

The full evaluation was run on 120 articles using:

`sshleifer/distilbart-cnn-6-6`

| Metric | Value |
|---|---:|
| ROUGE-1 F1 | 0.3683 |
| ROUGE-2 F1 | 0.1572 |
| ROUGE-L F1 | 0.2670 |
| n | 120 |

These results show that the pre-trained summarization model captures a reasonable amount of unigram and sequence-level overlap with the reference summaries. However, the lower ROUGE-2 score suggests that the generated summaries often use different phrasing or miss some specific phrase-level matches.

## Files Produced

- `summarize.py` — implements the summarization pipeline, single-document summarization, ROUGE scoring, and corpus-level evaluation.
- `summary_predictions.csv` — contains one row per article with the reference summary, predicted summary, and per-article ROUGE scores.
- `summary_metrics.json` — contains aggregate ROUGE-1, ROUGE-2, ROUGE-L, the number of evaluated examples, and the model name.
- `integrated-evaluation-report.md` — contains the final Module 7 integrated comparison report.

## Implementation Summary

The summarization pipeline follows these steps:

1. Load the article dataset from `data/tech_news_articles.csv`.
2. Load the reference summaries from `data/tech_news_summaries_reference.csv`.
3. Join both files using `article_id`.
4. Build a Hugging Face summarization pipeline.
5. Generate one predicted summary for each article.
6. Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 for each predicted summary.
7. Save all predictions to `summary_predictions.csv`.
8. Save aggregate metrics to `summary_metrics.json`.

## Notes

The model is loaded at runtime from Hugging Face Hub. The first run may take longer because the model weights need to be downloaded and cached locally. Later runs are faster because the cached model is reused.

On CPU, the full evaluation can take several minutes because it summarizes 120 articles.