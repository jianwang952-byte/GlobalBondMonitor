"""自动论文发现Agent系统的核心相似性计算模块。"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class PaperFeatures:
    """论文特征。"""

    paper_id: str
    embedding: Sequence[float]
    references: set[str]
    citations: set[str]
    keywords: set[str]
    authors: set[str]
    field: str


@dataclass(frozen=True)
class SimilarityWeights:
    """综合相似性权重，默认符合设计文档。"""

    semantic: float = 0.45
    citation: float = 0.25
    keyword: float = 0.15
    author: float = 0.10
    field: float = 0.05

    def validate(self) -> None:
        total = self.semantic + self.citation + self.keyword + self.author + self.field
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Weights must sum to 1.0, got {total}")


def cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    if len(v1) != len(v2):
        raise ValueError("Vector dimensions must match")

    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = sqrt(sum(a * a for a in v1))
    n2 = sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)


def normalized_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / sqrt(len(a) * len(b))


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def field_similarity(field_i: str, field_j: str, related_fields: Mapping[str, set[str]]) -> float:
    if field_i == field_j:
        return 1.0
    if field_j in related_fields.get(field_i, set()):
        return 0.5
    return 0.0


def citation_similarity(p_i: PaperFeatures, p_j: PaperFeatures, alpha: float = 0.5) -> float:
    sim_bc = normalized_overlap(p_i.references, p_j.references)
    sim_cc = normalized_overlap(p_i.citations, p_j.citations)
    return alpha * sim_bc + (1 - alpha) * sim_cc


def pair_similarity(
    p_i: PaperFeatures,
    p_j: PaperFeatures,
    weights: SimilarityWeights,
    related_fields: Mapping[str, set[str]],
    alpha: float = 0.5,
) -> float:
    weights.validate()
    sim_sem = cosine_similarity(p_i.embedding, p_j.embedding)
    sim_cite = citation_similarity(p_i, p_j, alpha=alpha)
    sim_key = jaccard_similarity(p_i.keywords, p_j.keywords)
    sim_author = jaccard_similarity(p_i.authors, p_j.authors)
    sim_field = field_similarity(p_i.field, p_j.field, related_fields)

    return (
        weights.semantic * sim_sem
        + weights.citation * sim_cite
        + weights.keyword * sim_key
        + weights.author * sim_author
        + weights.field * sim_field
    )


def aggregate_similarity(candidate_scores: Iterable[float], mode: str = "softmax") -> float:
    scores = list(candidate_scores)
    if not scores:
        return 0.0

    if mode == "mean":
        return sum(scores) / len(scores)
    if mode == "max":
        return max(scores)
    if mode == "softmax":
        exps = [exp(s) for s in scores]
        z = sum(exps)
        return sum((e / z) * s for e, s in zip(exps, scores))

    raise ValueError("mode must be one of: mean, max, softmax")


def similarity_to_seeds(
    candidate: PaperFeatures,
    seeds: Sequence[PaperFeatures],
    weights: SimilarityWeights,
    related_fields: Mapping[str, set[str]],
    alpha: float = 0.5,
    mode: str = "softmax",
) -> float:
    pair_scores = [
        pair_similarity(candidate, seed, weights=weights, related_fields=related_fields, alpha=alpha)
        for seed in seeds
    ]
    return aggregate_similarity(pair_scores, mode=mode)
