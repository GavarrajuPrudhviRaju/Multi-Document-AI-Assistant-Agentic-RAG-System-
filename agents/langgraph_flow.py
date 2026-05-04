from langgraph.graph import StateGraph
from typing import TypedDict

from rag.retriever import get_relevant_docs
from rag.generator import generate_answer


db = None
# Define state


# class GraphState(TypedDict):
#     query: str
#     context: str
#     answer: str

class GraphState(TypedDict):
    query: str
    context: str
    answer: str
    history: list
# Step 1: Retrieval


def retrieve(state):
    docs = get_relevant_docs(db, state["query"])
    context = " ".join([d.page_content for d in docs])
    return {"context": context}


# Step 2: Generation
# def generate(state):
#     answer = generate_answer(state["context"], state["query"])
#     return {"answer": answer}
def generate(state):
    history = "\n".join(state.get("history", []))

    prompt = f"""
Conversation History:
{history}

Context:
{state['context']}

Question:
{state['query']}
"""

    answer = generate_answer(state["context"], prompt)

    new_history = state.get("history", []) + [
        f"User: {state['query']}",
        f"AI: {answer}"
    ]

    return {
        "answer": answer,
        "history": new_history
    }


# Build graph
graph = StateGraph(GraphState)

graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)

graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "generate")

app = graph.compile()
