import sys

from rag.loader import load_pdf
from rag.chunking import chunk_text
from rag.embeddings import create_vector_store
from rag.retriever import get_relevant_docs
from rag.generator import generate_answer

from agents.agent import agent


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Step 1: Load PDF
file_path = "data/sample.pdf"
text = load_pdf(file_path)

print("\n[1] Document Loaded")

# Step 2: Chunking
chunks = chunk_text(text)
print(f"[2] Total Chunks: {len(chunks)}")

# Step 3: Vector DB
db = create_vector_store(chunks)
print("[3] Vector DB Ready")

# Step 4: Query
query = "Summarize this document"

docs = get_relevant_docs(db, query)
context = " ".join([d.page_content for d in docs])

print("\n[4] Retrieved Context Ready")

# Step 5: LLM Answer
response = generate_answer(context, query)
print("\n[5] LLM Response:\n", response)

# Step 6: Agent Response
agent_response = agent.run(f"""
Context:
{context}

User Query:
{query}
""")

print("\n[6] Agent Response:\n", agent_response)
