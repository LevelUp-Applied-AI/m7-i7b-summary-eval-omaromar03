"""
Module 7 Week B — Thursday Stretch (Honors): Summarize-then-QA.

Composes the Integration 7B summarizer with the Lab 7B QA pipeline.
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import summarize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import qa_utils  # noqa: E402
except ImportError as e:
    raise ImportError(
        "qa_utils.py not found. Copy build_qa_pipeline, predict_one, exact_match, "
        "token_f1, normalize_answer, and get_qa_model_name from your Lab 7B lab.py "
        "into stretch/thursday/qa_utils.py."
    ) from e


def _get_answer_and_score(result):
    if isinstance(result, dict):
        return result.get("answer", ""), float(result.get("score", 0.0))

    if isinstance(result, str):
        return result, 0.0

    return "", 0.0


def _get_article_text(row):
    for col in ["article", "text", "content", "body"]:
        if col in row.index:
            return str(row[col])

    raise ValueError("Could not find article text column. Expected article, text, content, or body.")


def qa_full_article(qa, question: str, article: str, max_chunk: int = 384) -> str:
    """
    Run QA over the full article, chunking with overlap when it exceeds max_chunk tokens.

    Returns the answer span from the highest-scoring chunk.
    """
    tokens = str(article).split()

    if len(tokens) <= max_chunk:
        result = qa_utils.predict_one(qa, question, article)
        answer, _ = _get_answer_and_score(result)
        return answer

    overlap = 64
    step = max_chunk - overlap

    best_answer = ""
    best_score = -1.0

    for start in range(0, len(tokens), step):
        end = start + max_chunk
        chunk = " ".join(tokens[start:end])

        result = qa_utils.predict_one(qa, question, chunk)
        answer, score = _get_answer_and_score(result)

        if score > best_score:
            best_score = score
            best_answer = answer

        if end >= len(tokens):
            break

    return best_answer


def qa_via_summary(qa, summ, question: str, article: str, max_summary_length: int = 120) -> str:
    """
    Summarize the article first, then run QA on the summary.

    Returns the answer string. Uses Integration 7B's summarize_one.
    """
    summary = summarize.summarize_one(
        summ,
        article,
        max_length=max_summary_length,
        min_length=30,
    )

    result = qa_utils.predict_one(qa, question, summary)
    answer, _ = _get_answer_and_score(result)

    return answer

def evaluate_strategies(qa, summ, test_set: pd.DataFrame, articles_df: pd.DataFrame) -> dict:
    """
    Run both strategies on every row of the test set; compute per-strategy EM/F1.
    """
    predictions = []

    strategy_a_em_scores = []
    strategy_a_f1_scores = []
    strategy_b_em_scores = []
    strategy_b_f1_scores = []

    articles_df["article_id"] = articles_df["article_id"].astype(str)
    test_set["article_id"] = test_set["article_id"].astype(str)

    for _, row in test_set.iterrows():
        qid = str(row["qid"])
        article_id = str(row["article_id"])
        question = str(row["question"])
        gold_answer = str(row["gold_answer"])

        matched = articles_df[articles_df["article_id"] == article_id]

        if matched.empty:
            raise ValueError(f"Article not found for article_id={article_id}")

        article = _get_article_text(matched.iloc[0])

        strategy_a_pred = qa_full_article(qa, question, article)
        strategy_b_pred = qa_via_summary(qa, summ, question, article)

        strategy_a_em = qa_utils.exact_match(strategy_a_pred, gold_answer)
        strategy_a_f1 = qa_utils.token_f1(strategy_a_pred, gold_answer)

        strategy_b_em = qa_utils.exact_match(strategy_b_pred, gold_answer)
        strategy_b_f1 = qa_utils.token_f1(strategy_b_pred, gold_answer)

        strategy_a_em_scores.append(strategy_a_em)
        strategy_a_f1_scores.append(strategy_a_f1)
        strategy_b_em_scores.append(strategy_b_em)
        strategy_b_f1_scores.append(strategy_b_f1)

        predictions.append(
            {
                "qid": qid,
                "question": question,
                "strategy_a_pred": strategy_a_pred,
                "strategy_b_pred": strategy_b_pred,
                "gold_answer": gold_answer,
                "strategy_a_em": strategy_a_em,
                "strategy_a_f1": strategy_a_f1,
                "strategy_b_em": strategy_b_em,
                "strategy_b_f1": strategy_b_f1,
            }
        )

    n = len(test_set)

    return {
        "strategy_a": {
            "em": sum(strategy_a_em_scores) / n,
            "f1": sum(strategy_a_f1_scores) / n,
            "n": n,
        },
        "strategy_b": {
            "em": sum(strategy_b_em_scores) / n,
            "f1": sum(strategy_b_f1_scores) / n,
            "n": n,
        },
        "predictions": predictions,
    }


def main() -> None:
    """Load test set + articles, build pipelines, run both strategies, write artifacts."""
    test_set = pd.read_csv("qa_test_set.csv")
    articles_df = pd.read_csv("../../data/tech_news_articles.csv")

    qa = qa_utils.build_qa_pipeline(qa_utils.get_qa_model_name())
    summ = summarize.build_summarizer(summarize.get_summarizer_model_name())

    result = evaluate_strategies(qa, summ, test_set, articles_df)

    pred_df = pd.DataFrame(result["predictions"])
    pred_df.to_csv("compose_predictions.csv", index=False)



    metrics = {
        "strategy_a": result["strategy_a"],
        "strategy_b": result["strategy_b"],
        "qa_model": qa_utils.get_qa_model_name(),
        "summarizer_model": summarize.get_summarizer_model_name(),
    }

    with open("compose_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Strategy A (full-article QA) — EM={result['strategy_a']['em']:.4f}, F1={result['strategy_a']['f1']:.4f}")
    print(f"Strategy B (summarize-then-QA) — EM={result['strategy_b']['em']:.4f}, F1={result['strategy_b']['f1']:.4f}")


if __name__ == "__main__":
    main()