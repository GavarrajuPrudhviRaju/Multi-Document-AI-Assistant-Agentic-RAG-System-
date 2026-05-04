from functools import lru_cache
import re

import config  # noqa: F401
from langchain_openai import ChatOpenAI
from openai import OpenAIError


@lru_cache(maxsize=1)
def get_llm():
    return ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )


def generate_answer(context, query):
    prompt = f"""
You are an AI assistant. Answer ONLY from the given context.

Context:
{context}

Question:
{query}

If the answer is not in the context, say "I don't know".
"""
    try:
        return get_llm().invoke(prompt).content
    except OpenAIError as error:
        print(f"[warning] OpenAI generation failed: {error}")
        return _local_answer(context, query)


def _local_answer(context, query):
    cleaned_context = " ".join(context.split())
    if not cleaned_context:
        return "I don't know"

    if "summarize" in query.lower() or "summary" in query.lower():
        return cleaned_context[:700]

    query_terms = set(re.findall(r"\w+", query.lower()))
    sentences = re.split(r"(?<=[.!?])\s+", cleaned_context)
    best_sentence = max(
        sentences,
        key=lambda sentence: len(query_terms & set(re.findall(r"\w+", sentence.lower()))),
        default="",
    )
    return best_sentence or "I don't know"
