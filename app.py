"""Projector-friendly Streamlit interface for live review analysis."""

from html import escape

import streamlit as st

from pipelines import (
    DEMO, FULL_EXAMPLE, SENTIMENT_LABELS, SentimentPipeline, TopicPipeline, clean_text,
)


@st.cache_resource(show_spinner="Loading the two local models…")
def load_models():
    return TopicPipeline(), SentimentPipeline()


def bar(label, value, predicted=False):
    percentage = f"{100 * value:.1f}%"
    badge = '<span class="predicted-label">Predicted</span>' if predicted else ""
    label = escape(label)
    return f"""
      <div class="result-row{' predicted' if predicted else ''}">
        <div class="bar-label"><span>{label} {badge}</span><strong>{percentage}</strong></div>
        <div class="bar-track" role="meter" aria-label="{label}" aria-valuemin="0"
             aria-valuemax="100" aria-valuenow="{100 * value:.6f}" aria-valuetext="{percentage}">
          <div class="bar-fill" style="width: {100 * value:.6f}%"></div>
        </div>
      </div>
    """


def chart(rows):
    return rows + '<div class="chart-scale" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></div>'


def panel(key, heading, subtitle, content):
    st.html(f"""
      <section class="result-panel {key}-panel" aria-labelledby="{key}-heading">
        <h2 id="{key}-heading">{heading}</h2>
        <p class="chart-title">{subtitle}</p>
        {content}
      </section>
    """)


def main():
    st.set_page_config(page_title="Product Review Analysis | CSCI 185", layout="wide")
    st.html(DEMO / "style.css")
    st.html('<header class="page-heading"><p>CSCI 185 Final Project</p><h1>Product Review Analysis</h1></header>')
    try:
        topics, sentiment = load_models()
    except (OSError, ValueError) as error:
        st.error(f"Could not load the local models. Follow the setup steps in README.md. {error}")
        st.stop()

    with st.form("review_form", border=False):
        review = st.text_area("English product review", value=FULL_EXAMPLE, height=114)
        clicked = st.form_submit_button("Analyze", type="primary")

    if clicked:
        st.session_state.result = None
        if not review.strip():
            st.warning("Enter an English product review, then click Analyze.")
        else:
            cleaned = clean_text(review)
            st.session_state.result = topics.distribution(cleaned), sentiment.probabilities(cleaned)

    result = st.session_state.get("result")
    topic_content = sentiment_content = '<p class="panel-message">Results appear after you click Analyze.</p>'
    if result is not None:
        weights, probabilities = result
        if weights is None:
            topic_content = '<p class="panel-message">No words in this review matched the LDA vocabulary.</p>'
        else:
            top_three = sorted(range(len(weights)), key=lambda index: -weights[index])[:3]
            topic_content = chart("".join(bar(topics.labels[index], weights[index]) for index in top_three))
        winner = max(range(len(probabilities)), key=probabilities.__getitem__)
        sentiment_content = chart("".join(
            bar(label, value, predicted=index == winner)
            for index, (label, value) in enumerate(zip(SENTIMENT_LABELS, probabilities))
        ))

    left, right = st.columns(2, gap="medium")
    with left:
        panel("topic", "What is the review about?", "Top three LDA topics · weights out of all 13", topic_content)
    with right:
        panel("sentiment", "How does the reviewer feel?", "Sentiment probabilities (softmax)", sentiment_content)


if __name__ == "__main__":
    main()
