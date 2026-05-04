# Multi-Document AI Assistant (Agentic RAG System)

## 🎥 Demo




## 🚀 Overview
This project is an end-to-end AI system that enables document-based question answering and summarization using Retrieval-Augmented Generation (RAG) and Agentic AI workflows.

## 🧠 Features
- PDF document ingestion
- Semantic search using FAISS
- RAG-based question answering
- Agentic workflow (LangChain)
- Stateful orchestration (LangGraph)
- FastAPI deployment

## 🏗️ Architecture
1. Document Loader → Extract text
2. Chunking → Split text
3. Embeddings → Vector representation
4. FAISS → Storage & retrieval
5. LLM → Response generation
6. Agent → Tool selection

## 🛠️ Tech Stack
- Python
- LangChain, LangGraph
- OpenAI API
- FAISS
- FastAPI

## ▶️ How to Run

```bash
pip install -r requirements.txt