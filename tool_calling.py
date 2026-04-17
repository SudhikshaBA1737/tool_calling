import os
import json
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

# ==========================================
# Load Environment Variables (.env)
# ==========================================
load_dotenv()

if not os.getenv("TAVILY_API_KEY"):
    print("ERROR: Tavily API key not found. Check your .env file.")
else:
    print("Tavily API key loaded successfully.")


# ==========================================
# Exercise 1 — Define Tools
# ==========================================

@tool
def web_search(query: str) -> str:
    """Fetch real-time web results using Tavily."""
    try:
        search = TavilySearch(api_key=os.getenv("TAVILY_API_KEY"), max_results=3)
        results = search.invoke({"query": query})
        return json.dumps(results, indent=2)
    except Exception as e:
        return f"Error in web_search: {e}"


@tool
def summarize(text: str) -> str:
    """Summarize text into a short paragraph."""
    try:
        llm = ChatOllama(model="llama3.2")
        prompt = f"Summarize the following text in a short paragraph:\n\n{text}"
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Error in summarize: {e}"


@tool
def notes(text: str) -> str:
    """Convert text into structured notes with Title and Content."""
    try:
        llm = ChatOllama(model="llama3.2")
        prompt = f"Convert the following into notes with Title and Content:\n\n{text}"
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Error in notes: {e}"

tools = [web_search, summarize, notes]
# ==========================================
# Standalone Tool Testing
# ==========================================

def test_tools_standalone():
    print("\n--- Testing Tools Standalone ---")

    print("\n[web_search]")
    print(web_search.invoke({"query": "latest AI news"}))

    print("\n[summarize]")
    print(summarize.invoke({
        "text": "LangChain is an open-source framework that simplifies building applications using large language models."
    }))

    print("\n[notes]")
    print(notes.invoke({
        "text": "LangChain helps developers build AI applications efficiently."
    }))


# ==========================================
# Exercise 2 — Manual Tool Calling Loop
# ==========================================

tools_dict = {
    "web_search": web_search,
    "summarize": summarize,
    "notes": notes
}


def manual_agent_loop(query: str, max_iterations: int = 5):
    print(f"\n[Manual Agent] Query: {query}")

    llm = ChatOllama(model="llama3.2")

    system_prompt = """
You are an AI assistant that can use tools.

You MUST respond ONLY in valid JSON.

If you need a tool:
{
  "tool": "tool_name",
  "args": { "param": "value" }
}

If finished:
{
  "final_answer": "your answer"
}

Rules:
- Use web_search for latest or real-time information
- Use summarize to shorten content
- Use notes to structure content
- If task requires both search and summarize:
  FIRST call web_search, THEN summarize

Available tools:
web_search(query)
summarize(text)
notes(text)
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]

    for _ in range(max_iterations):
        response = llm.invoke(messages)
        res_text = response.content.strip()

        # Clean markdown formatting
        if res_text.startswith("```json"):
            res_text = res_text[7:]
        elif res_text.startswith("```"):
            res_text = res_text[3:]
        if res_text.endswith("```"):
            res_text = res_text[:-3]

        res_text = res_text.strip().replace("\n", "")

        try:
            parsed = json.loads(res_text)
        except json.JSONDecodeError:
            messages.append({"role": "assistant", "content": res_text})
            messages.append({
                "role": "user",
                "content": "ERROR: Return ONLY valid JSON."
            })
            continue

        # Final Answer
        if "final_answer" in parsed:
            print(f">>> Final Answer: {parsed['final_answer']}\n")
            return parsed["final_answer"]

        # Tool Call
        if "tool" in parsed:
            tool_name = parsed["tool"]
            args = parsed.get("args", {})

            print(f"--> Tool Selected: {tool_name} | Args: {args}")

            if tool_name in tools_dict:
                result = tools_dict[tool_name].invoke(args)
                print(f"    Tool Result (snippet): {str(result)[:150]}...")

                messages.append({"role": "assistant", "content": res_text})
                messages.append({
                    "role": "user",
                    "content": f"Observation: {result}"
                })
            else:
                messages.append({
                    "role": "user",
                    "content": f"ERROR: Unknown tool {tool_name}"
                })

    print("⚠️ Stopped: Max iterations reached\n")
    return None


# ==========================================
# Exercise 4 — ReAct Agent (LangGraph)
# ==========================================

def run_react_agent(query: str):
    print(f"\n[ReAct Agent] Query: {query}")

    agent = create_agent(
        model=llm,
        tools=tools
    )

    response = agent.invoke({
        "messages": [{"role": "user", "content": query}]
    })

    print(">>> Final Answer:", response["messages"][-1].content)


# ==========================================
# Main Execution (Exercise 3)
# ==========================================

if __name__ == "__main__":

    # Test tools independently
    test_tools_standalone()

    # Test queries
    queries = [
        "What is the latest news on OpenAI?",
        "Summarize this paragraph: LangChain is an open-source framework designed to simplify the creation of applications using LLMs.",
        "Find the latest news on AI agents and summarize it"
    ]

    print("\n" + "=" * 50)
    print("MANUAL TOOL-CALLING AGENT")
    print("=" * 50)

    for q in queries:
        manual_agent_loop(q)

    print("\n" + "=" * 50)
    print("LANGGRAPH REACT AGENT")
    print("=" * 50)

    for q in queries:
        run_react_agent(q)