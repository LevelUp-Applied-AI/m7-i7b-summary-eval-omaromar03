import re
import string
from collections import Counter
from transformers import pipeline


def normalize_answer(text: str) -> str:
    text = text.lower()

    text = "".join(ch for ch in text if ch not in set(string.punctuation))

    text = re.sub(r"\b(a|an|the)\b", " ", text)

    text = " ".join(text.split())

    return text


def exact_match(prediction: str, gold: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


def get_qa_model_name() -> str:
    return "distilbert-base-cased-distilled-squad"


def build_qa_pipeline(model_name: str):
    return pipeline("question-answering", model=model_name)


def predict_one(qa, question: str, context: str):
    result = qa(question=question, context=context)

    return {
        "answer": result.get("answer", ""),
        "score": float(result.get("score", 0.0)),
        "start": result.get("start", None),
        "end": result.get("end", None),
    }
