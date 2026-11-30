"""Local inference for the two final CSCI 185 pipelines."""

import hashlib
import html
import json
import os
import re
import unicodedata
from math import isclose
from pathlib import Path
from threading import Lock

DEMO = Path(__file__).resolve().parent
MODELS = DEMO / "models"
LDA_MODEL = MODELS / "lda_gibbs_model.bin"
LDA_MAPPING = MODELS / "lda_mapping.json"
MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
ROBERTA_PATH = MODELS / "roberta" / MODEL_REVISION
ROBERTA_SHA256 = {
    "config.json": "d2fba19997da698157196ba16f5fcb30a97a7551cef6845a0f3d743ee19c6129",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "pytorch_model.bin": "4d24a3e32a88ed1c4e5b789fc6644e2e767500554e954b27dccf52a8e762cbae",
    "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "vocab.json": "06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab",
}
SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")
FULL_EXAMPLE = "The headphones sound great, but the left side stopped working after a week."
SHORT_EXAMPLE = "The headphones sound great."

# From the original corpus preparation in .work/build_notebook.py.
TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SPACE = re.compile(r"\s+")
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
STOP_WORDS = frozenset("""a an the and or but if while of at by for with about to from in on
into through during before after above below between out up down over under again further
then once here there when where why how all any both each few more most other some such
only own same so than too very can will just should now i me my myself we our ours ourselves
you your yours yourself yourselves he him his himself she her hers herself it its itself they
them their theirs themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing as until because also would could get got""".split())
LDA_EXTRA_STOP_WORDS = frozenset("one two three four five star stars".split())


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def clean_text(text):
    text = TAG.sub(" ", html.unescape(text))
    text = URL.sub(" ", text)
    return SPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def topic_tokens(cleaned_text):
    normalized = cleaned_text.replace("’", "'").lower()
    return [word for word in TOKEN.findall(normalized) if word not in STOP_WORDS]


def sentiment_preprocess(text):
    """Apply the project's RoBERTa placeholders to the cleaned input."""
    tokens = []
    for token in text.split(" "):
        if token.startswith("@") and len(token) > 1:
            token = "@user"
        elif token.startswith("http"):
            token = "http"
        tokens.append(token)
    return " ".join(tokens)


class TopicPipeline:
    def __init__(self):
        import tomotopy as tp

        mapping = json.loads(LDA_MAPPING.read_text(encoding="utf-8"))
        if sha256(LDA_MODEL) != mapping["artifact_sha256"]:
            raise ValueError("The local LDA model failed the preparation checksum.")
        self.model = tp.LDAModel.load(str(LDA_MODEL))
        self.labels = tuple(topic["label"] for topic in mapping["topics_by_model_id"])
        self.saved_topic_ids = tuple(topic["saved_id"] for topic in mapping["topics_by_model_id"])
        self.vocabulary = frozenset(self.model.used_vocabs)
        if self.model.k != 13 or sorted(self.saved_topic_ids) != list(range(13)):
            raise ValueError("The prepared LDA model needs a complete 13-topic mapping.")
        if len(self.vocabulary) != mapping["vocabulary_size"]:
            raise ValueError("The prepared LDA model and vocabulary do not match.")
        self.lock = Lock()

    def distribution(self, cleaned_text):
        words = [word for word in topic_tokens(cleaned_text)
                 if word not in LDA_EXTRA_STOP_WORDS and word in self.vocabulary]
        if not words:
            return None
        with self.lock:
            document = self.model.make_doc(words)
            weights, _ = self.model.infer(document, iterations=100, workers=1)
        return tuple(float(weight) for weight in weights)


class SentimentPipeline:
    def __init__(self):
        if any(not (ROBERTA_PATH / name).is_file() for name in ROBERTA_SHA256):
            raise FileNotFoundError("The local RoBERTa snapshot is incomplete. Run prepare.py first.")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.tokenizer = AutoTokenizer.from_pretrained(
            ROBERTA_PATH, use_fast=True, local_files_only=True
        )
        self.tokenizer.truncation_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            ROBERTA_PATH, local_files_only=True, torch_dtype=torch.float32,
            attn_implementation="eager", use_safetensors=False, weights_only=True,
        ).to("cpu").eval()
        actual_labels = tuple(self.model.config.id2label[i].lower()
                              for i in range(self.model.config.num_labels))
        if actual_labels != tuple(label.lower() for label in SENTIMENT_LABELS):
            raise ValueError(f"Unexpected RoBERTa class order: {actual_labels}")

    def probabilities(self, cleaned_text):
        encoded = self.tokenizer(
            sentiment_preprocess(cleaned_text), padding="max_length", truncation=True,
            max_length=256, return_tensors="pt",
        )
        with self.torch.inference_mode():
            logits = self.model(**encoded).logits
            probabilities = tuple(logits.softmax(dim=-1)[0].tolist())
        if not isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError("RoBERTa probabilities did not sum to 1.")
        return probabilities
