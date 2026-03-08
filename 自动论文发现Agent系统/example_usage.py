from similarity_model import PaperFeatures, SimilarityWeights, similarity_to_seeds


def main() -> None:
    related_fields = {
        "NLP": {"IR", "ML"},
        "IR": {"NLP", "ML"},
    }

    seed_1 = PaperFeatures(
        paper_id="s1",
        embedding=[0.1, 0.7, 0.2],
        references={"r1", "r2", "r3"},
        citations={"c1", "c2"},
        keywords={"transformer", "retrieval", "ranking"},
        authors={"Alice", "Bob"},
        field="NLP",
    )
    seed_2 = PaperFeatures(
        paper_id="s2",
        embedding=[0.2, 0.6, 0.2],
        references={"r2", "r4"},
        citations={"c2", "c3"},
        keywords={"bert", "retrieval", "search"},
        authors={"Carol", "Bob"},
        field="IR",
    )
    candidate = PaperFeatures(
        paper_id="cand-1",
        embedding=[0.15, 0.65, 0.2],
        references={"r1", "r4", "r9"},
        citations={"c2", "c8"},
        keywords={"retrieval", "ranking", "dense"},
        authors={"Alice", "David"},
        field="NLP",
    )

    score = similarity_to_seeds(
        candidate=candidate,
        seeds=[seed_1, seed_2],
        weights=SimilarityWeights(),
        related_fields=related_fields,
        mode="softmax",
    )
    print(f"candidate={candidate.paper_id} score={score:.4f}")


if __name__ == "__main__":
    main()
