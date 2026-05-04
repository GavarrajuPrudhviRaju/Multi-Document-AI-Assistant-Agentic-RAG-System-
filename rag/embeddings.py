import config  # noqa: F401
import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from openai import OpenAIError


class LocalHashEmbeddings(Embeddings):
    """Small offline embedding fallback for local smoke tests."""

    def __init__(self, dimensions=384):
        self.dimensions = dimensions

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"\w+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            return vector
        return [value / norm for value in vector]


def create_vector_store(chunks):
    embeddings = OpenAIEmbeddings()
    try:
        return FAISS.from_texts(chunks, embeddings)
    except OpenAIError as error:
        print(f"[warning] OpenAI embeddings failed: {error}")
        print("[warning] Falling back to local hash embeddings for this run.")
        return FAISS.from_texts(chunks, LocalHashEmbeddings())
