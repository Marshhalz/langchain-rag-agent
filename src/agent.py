from langchain_community.chat_models import ChatOllama
from langchain.agents import initialize_agent, AgentType, load_tools
from langchain_core.tools import Tool
from langchain.memory import ConversationBufferMemory
from langchain_experimental.tools import PythonREPLTool

from . import config


def _retriever_tool(store):
    retriever = store.as_retriever(search_kwargs={"k": config.RETRIEVAL_K})

    def search_docs(q):
        hits = retriever.get_relevant_documents(q)
        if not hits:
            return "No relevant documents found. Try the web Search tool."
        return "\n\n".join(f"[{i+1}] {d.page_content}" for i, d in enumerate(hits))

    return Tool(
        name="document_retriever",
        func=search_docs,
        description=(
            "Searches the local document index for the user's question. "
            "Use this FIRST for any question that might be answered by the indexed docs. "
            "If it returns 'No relevant documents found', fall back to the Search tool."
        ),
    )


def _build_tools(store):
    tools = [_retriever_tool(store)]

    if config.SERPAPI_KEY:
        tools.extend(load_tools(["serpapi"]))
    else:
        print("warn: SERPAPI_API_KEY not set — web search disabled")

    tools.append(PythonREPLTool())
    return tools


def build(store):
    llm = ChatOllama(model=config.LLM_MODEL, temperature=0.0)
    tools = _build_tools(store)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=7,
        early_stopping_method="force",
    )

    print(f"agent ready — tools: {[t.name for t in tools]}")
    return agent
