import sys

from rag.chunking import chunk_text
from rag.embeddings import create_vector_store
from rag.generator import generate_answer
from rag.loader import load_pdf
from rag.retriever import get_relevant_docs


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    file_path = "data/sample.pdf"
    query = "What is this document about?"

    text = load_pdf(file_path)
    print("\n--- RAW TEXT ---\n")
    print(text[:500])

    chunks = chunk_text(text)
    print(f"\nTotal Chunks: {len(chunks)}")

    db = create_vector_store(chunks)
    print("\nVector DB created successfully")

    docs = get_relevant_docs(db, query)
    print("\n--- RETRIEVED DOCS ---\n")
    for index, doc in enumerate(docs, start=1):
        print(f"\nChunk {index}:\n", doc.page_content[:300])

    context = " ".join(doc.page_content for doc in docs)
    print("\n--- FINAL CONTEXT ---\n", context[:500])

    response = generate_answer(context, query)
    print("\n--- FINAL ANSWER ---\n")
    print(response)


if __name__ == "__main__":
    main()
