# from langchain.chat_models import ChatOpenAI

# llm = ChatOpenAI(temperature=0)


# def generate_answer(context, query):
#     prompt = f"""
#     Answer the question using the context below.

#     Context:
#     {context}

#     Question:
#     {query}
#     """
#     return llm.predict(prompt)


from fastapi import FastAPI
from fastapi import HTTPException
from rag.loader import load_pdf
from rag.chunking import chunk_text
from rag.embeddings import create_vector_store
from rag.retriever import get_relevant_docs
from rag.generator import generate_answer

app = FastAPI()

db = None


@app.post("/upload")
def upload(file_path: str):
    global db
    text = load_pdf(file_path)
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in the PDF")
    db = create_vector_store(chunks)
    return {"message": "Document processed"}


@app.get("/query")
def query(q: str):
    if db is None:
        raise HTTPException(status_code=400, detail="Upload a document before querying")
    docs = get_relevant_docs(db, q)
    context = " ".join([d.page_content for d in docs])
    answer = generate_answer(context, q)
    return {"response": answer}
