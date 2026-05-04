from agents.tools import qa_tool, summarize_tool


class SimpleRagAgent:
    def run(self, input_text):
        if "summarize" in input_text.lower() or "summary" in input_text.lower():
            context = input_text.split("User Query:", 1)[0]
            return summarize_tool(context.replace("Context:", "", 1))
        return qa_tool(input_text)


agent = SimpleRagAgent()
