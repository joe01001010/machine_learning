"""Comparable answer metrics, shared by scratch models, Qwen, and the agent pipeline.

EM uses lowercase word tokens / English article / whitespace normalization.
Punctuation supplies token boundaries consistently for generated and gold text.
ROUGE-L is token-level LCS F1 on those same normalized tokens,
without stemming. All aggregate scores are fractions between zero and one.
"""

import re


def normalize_answer(text):
    text = str(text or "").lower()
    # Keep tokenized scratch output and raw LLM/reference text comparable.
    # For example, both "long-term" and "long - term" become "long term".
    text = " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, reference):
    return float(normalize_answer(prediction) == normalize_answer(reference))


def rouge_l(prediction, reference):
    """Token LCS F1; the shorter sequence determines working-memory size."""
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    if len(expected) > len(predicted):
        predicted, expected = expected, predicted
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for j, other in enumerate(expected, 1):
            current.append(previous[j - 1] + 1 if token == other
                           else max(current[-1], previous[j]))
        previous = current
    # F1 = 2 * LCS / (number of predicted tokens + number of reference tokens).
    return 2.0 * previous[-1] / (len(predicted) + len(expected))


def per_sample_scores(prediction, reference):
    return {"exact_match": exact_match(prediction, reference),
            "rouge_l": rouge_l(prediction, reference)}


def score_predictions(rows):
    rows = list(rows)
    if not rows:
        return {"exact_match": 0.0, "rouge_l": 0.0, "count": 0,
                "exact_matches": 0}
    scores = [per_sample_scores(row.get("prediction", ""), row["correct_answer"])
              for row in rows]
    matches = sum(score["exact_match"] for score in scores)
    return {"exact_match": matches / len(rows),
            "rouge_l": sum(score["rouge_l"] for score in scores) / len(rows),
            "count": len(rows), "exact_matches": int(matches)}
