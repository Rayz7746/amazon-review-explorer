"""Offline smoke test using the original demo's label mapping and sentiment outputs."""

from math import isclose

from pipelines import (
    FULL_EXAMPLE, SHORT_EXAMPLE, SENTIMENT_LABELS, SentimentPipeline, TopicPipeline,
    clean_text, sentiment_preprocess, topic_tokens,
)

# Indexed by saved topic ID from the original project's label table.
TOPIC_LABELS = (
    "Computer Software & Systems",
    "Games & Entertainment",
    "Product Durability & Failure",
    "Audio Quality",
    "General Opinions",
    "Product Fit & Construction",
    "Software Issues",
    "Positive Feedback",
    "Battery & Device Functionality",
    "Product Complaints & Returns",
    "Device Accessories",
    "Kitchenware & Drinkware",
    "TV & Streaming",
)
PROBES = (
    (FULL_EXAMPLE, (0.39745843, 0.38035437, 0.22218724)),
    (SHORT_EXAMPLE, (0.00381620, 0.01888912, 0.97729468)),
    ("the and or xyzzyplugh 123", (0.05911713, 0.88751209, 0.05337077)),
)


def main():
    topics, sentiment = TopicPipeline(), SentimentPipeline()
    assert all(label == TOPIC_LABELS[topic_id]
               for topic_id, label in zip(topics.saved_topic_ids, topics.labels, strict=True))
    assert len(topics.vocabulary) == 5411
    assert topic_tokens(clean_text("The &amp; <b>headphones</b> didn't work!")) == [
        "headphones", "didn't", "work",
    ]
    assert sentiment_preprocess("Hi  @seller, see http://example.org") == "Hi  @user see http"
    print("Verified all 13 topic ID labels, the vocabulary, and preprocessing.")
    for review, expected in PROBES:
        text = clean_text(review)
        weights, probabilities = topics.distribution(text), sentiment.probabilities(text)
        if review.startswith("The headphones"):
            assert weights is not None and len(weights) == len(TOPIC_LABELS)
            assert isclose(sum(weights), 1.0, abs_tol=1e-6)
            top_topic = max(range(len(weights)), key=weights.__getitem__)
            topic_summary = f"{topics.labels[top_topic]} ({weights[top_topic]:.1%})"
        else:
            assert weights is None
            topic_summary = "no LDA vocabulary match"
        assert isclose(sum(probabilities), 1.0, abs_tol=1e-6)
        assert all(abs(actual - reference) < 1e-4
                   for actual, reference in zip(probabilities, expected, strict=True))
        summary = ", ".join(f"{label} {p:.1%}" for label, p in zip(SENTIMENT_LABELS, probabilities))
        print(f"{topic_summary}; {summary}")
    print("Offline smoke test passed.")


if __name__ == "__main__":
    main()
