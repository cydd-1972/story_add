from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def token_f1(prediction: str, references: list[str]) -> float:
    if not references:
        return 0.0
    return max(_single_f1(prediction, reference) for reference in references)


def sentence_bleu(prediction: str, references: list[str], max_n: int = 4) -> float:
    if not references:
        return 0.0
    return max(_single_bleu(prediction, reference, max_n=max_n) for reference in references)


def _single_f1(prediction: str, reference: str) -> float:
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = Counter(pred_tokens) & Counter(ref_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _single_bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = _ngrams(pred_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)
        if not pred_ngrams:
            precisions.append(1e-9)
            continue
        overlap = Counter(pred_ngrams) & Counter(ref_ngrams)
        precisions.append(max(sum(overlap.values()) / len(pred_ngrams), 1e-9))
    geo_mean = math.exp(sum(math.log(value) for value in precisions) / max_n)
    brevity = 1.0 if len(pred_tokens) > len(ref_tokens) else math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1))
    return brevity * geo_mean


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[index : index + n]) for index in range(0, len(tokens) - n + 1)]
