# def summarize_tool(text):
#     return f"Summary: {text[:200]}"


# def qa_tool(context, question):
#     return f"Answer based on context: {context[:200]}"


from rag.generator import generate_answer


def qa_tool(input_text):
    if "QUESTION:" in input_text:
        context, question = input_text.split("QUESTION:", 1)
    elif "User Query:" in input_text:
        context, question = input_text.split("User Query:", 1)
        context = context.replace("Context:", "", 1)
    else:
        context = input_text
        question = input_text
    return generate_answer(context, question)


def summarize_tool(text):
    return " ".join(text.split())[:700]
