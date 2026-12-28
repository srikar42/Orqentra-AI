from collections import Counter
from typing import Any


def analyze_sentiment(text: str) -> dict[str, Any]:
    """Lexicon-based English sentiment."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer().polarity_scores(text[:50000])


def extract_keywords(text: str) -> dict[str, Any]:
    """English NLP with optional locally installed spaCy NER. Separate texts with ||."""
    import nltk
    import spacy
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    tokens = nltk.wordpunct_tokenize(text[:50000])
    words = [
        w.lower() for w in tokens if w.isalpha() and w.lower() not in ENGLISH_STOP_WORDS
    ]
    result = dict(
        tokens=tokens[:50],
        count=len(tokens),
        filtered=words[:50],
        keywords=Counter(words).most_common(15),
    )
    if "||" in text and words:
        v = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(
            text.split("||", 1)
        )
        result["cosine_similarity"] = float(cosine_similarity(v[0], v[1])[0, 0])
    if spacy.util.is_package("en_core_web_sm"):
        result["entities"] = [
            (e.text, e.label_) for e in spacy.load("en_core_web_sm")(text[:50000]).ents
        ][:50]
    else:
        result["entities"] = (
            "Install en_core_web_sm for local NER or enable a language model."
        )
    return result


def generate_report(title: str, body: str) -> dict[str, Any]:
    """Package a reviewed Markdown report."""
    if not body.strip() or len(body) > 90000:
        raise ValueError("Report size")
    return dict(markdown=f"# {title[:100]}\n\n{body.strip()}\n")
