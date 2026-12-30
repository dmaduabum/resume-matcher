"""Text embedding backends.

``SentenceTransformerEmbedder`` (default when installed) gives semantic
matches: "built causal forests" lines up with "heterogeneous treatment
effect estimation". ``TfidfEmbedder`` needs no model download and is used as
a fallback and in tests. ``OpenAIEmbedder`` uses the OpenAI API.
"""

import os

import numpy as np


def _normalize(x):
    x = np.asarray(x, dtype=float)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class TfidfEmbedder:
    """Word and bigram TF-IDF, fit on the texts being compared."""

    name = "TF-IDF (keyword overlap)"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                    sublinear_tf=True, min_df=1)
        self._fitted = False

    def fit(self, corpus):
        self._vec.fit(corpus)
        self._fitted = True
        return self

    def encode(self, texts):
        if not self._fitted:
            self.fit(texts)
        return _normalize(self._vec.transform(texts).toarray())


class SentenceTransformerEmbedder:
    name = "Sentence embeddings"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model)
        self.name = f"Sentence embeddings ({model.split('/')[-1]})"

    def fit(self, corpus):
        return self

    def encode(self, texts):
        return _normalize(self._model.encode(list(texts), show_progress_bar=False))


class OpenAIEmbedder:
    name = "OpenAI embeddings"

    def __init__(self, model="text-embedding-3-small", api_key=None):
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model
        self.name = f"OpenAI embeddings ({model})"

    def fit(self, corpus):
        return self

    def encode(self, texts):
        texts = [t[:8000] for t in texts]
        out = []
        for i in range(0, len(texts), 256):
            resp = self._client.embeddings.create(model=self._model, input=texts[i:i + 256])
            out.extend(d.embedding for d in resp.data)
        return _normalize(out)


def get_embedder(kind="auto"):
    """Return an embedder. ``kind`` is "auto", "sentence", "openai" or "tfidf".

    "auto" tries sentence-transformers, then falls back to TF-IDF.
    """
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind == "openai":
        return OpenAIEmbedder()
    if kind in ("sentence", "auto"):
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            if kind == "sentence":
                raise
    return TfidfEmbedder()
