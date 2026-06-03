"""
AI Agent — Document Research Agent
Demonstrates: LangChain agents, tool use, multi-step reasoning
Can answer questions that require multiple retrieval steps + calculations
"""

import os
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import Tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_community.vectorstores import FAISS


def build_research_agent(vectorstore: FAISS, llm=None) -> AgentExecutor:
    """
    Build a ReAct-style agent that can:
    1. Search documents for facts
    2. Summarize sections
    3. Compare information across documents
    4. Answer multi-hop questions
    """

    def search_documents(query: str) -> str:
        """Search indexed documents and return relevant passages."""
        if vectorstore is None:
            return "No documents indexed."
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant information found."
        results = []
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source_filename", "Unknown")
            results.append(f"[Source {i}: {src}]\n{doc.page_content}")
        return "\n\n---\n\n".join(results)

    def summarize_topic(topic: str) -> str:
        """Retrieve and summarize all content about a topic."""
        if vectorstore is None:
            return "No documents indexed."
        retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
        docs = retriever.invoke(topic)
        combined = "\n\n".join([d.page_content for d in docs])
        return combined[:3000]

    tools = [
        Tool(
            name="search_documents",
            func=search_documents,
            description=(
                "Search the indexed documents for specific information. "
                "Input should be a clear search query. "
                "Use this for factual lookups, definitions, or finding specific data."
            )
        ),
        Tool(
            name="summarize_topic",
            func=summarize_topic,
            description=(
                "Retrieve all content related to a topic and return it for summarization. "
                "Use this when you need a comprehensive overview of a subject across documents."
            )
        ),
    ]

    if llm is None:
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if azure_endpoint:
            llm = AzureChatOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                azure_deployment=os.getenv("AZURE_CHAT_DEPLOYMENT", "gpt-4o"),
                api_version="2024-02-15-preview",
                temperature=0,
            )
        else:
            llm = ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                model="gpt-4o",
                temperature=0,
            )

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert research assistant with access to indexed documents. "
            "Use tools to find accurate information before answering. "
            "Always cite the source document when presenting facts. "
            "Think step by step and use multiple tool calls if needed for complex questions."
        )),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
