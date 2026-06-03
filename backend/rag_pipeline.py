"""
RAG Pipeline — Core implementation
Uses LangChain + Azure OpenAI (falls back to OpenAI) + FAISS vector store
Demonstrates: document loading, chunking, embedding, retrieval, and chain-of-thought QA
"""

import os
import uuid
import logging
from typing import Optional
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import Document
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import PromptTemplate

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an intelligent document assistant. Answer questions based strictly on the provided context.
If the answer is not found in the context, say "I couldn't find that information in the uploaded documents."

Always:
- Be concise and factual
- Cite the source document when relevant
- Indicate if information is partial or uncertain

Context: {context}
Chat History: {chat_history}
Question: {question}

Answer:"""


class RAGPipeline:
    """
    Production-grade RAG pipeline with:
    - Azure OpenAI (primary) / OpenAI (fallback) support
    - FAISS vector store with persistent index
    - Conversation memory (last 5 turns)
    - Multi-format document ingestion (PDF, DOCX, TXT, MD)
    - Configurable chunking strategy
    """

    def __init__(self):
        self.vectorstore: Optional[FAISS] = None
        self.chain: Optional[ConversationalRetrievalChain] = None
        self.sessions: dict = {}
        self.doc_stats: list[dict] = []

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        self.llm, self.embeddings = self._init_models()
        self.prompt = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=SYSTEM_PROMPT
        )

    def _init_models(self):
        """Initialize LLM and embeddings — prefers Azure OpenAI, falls back to OpenAI."""
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_key = os.getenv("AZURE_OPENAI_API_KEY")

        if azure_endpoint and azure_key:
            logger.info("Using Azure OpenAI")
            llm = AzureChatOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=azure_key,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
                azure_deployment=os.getenv("AZURE_CHAT_DEPLOYMENT", "gpt-4o"),
                temperature=0.0,
                max_tokens=1500,
            )
            embeddings = AzureOpenAIEmbeddings(
                azure_endpoint=azure_endpoint,
                api_key=azure_key,
                azure_deployment=os.getenv("AZURE_EMBED_DEPLOYMENT", "text-embedding-3-large"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
            )
        else:
            logger.info("Using OpenAI (set AZURE_OPENAI_* env vars for Azure)")
            llm = ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                temperature=0.0,
                max_tokens=1500,
            )
            embeddings = OpenAIEmbeddings(
                api_key=os.getenv("OPENAI_API_KEY"),
                model="text-embedding-3-large",
            )

        return llm, embeddings

    def _load_document(self, file_path: str, filename: str) -> list[Document]:
        """Load document based on file extension."""
        suffix = Path(file_path).suffix.lower()
        loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": Docx2txtLoader,
            ".md": UnstructuredMarkdownLoader,
        }
        loader_cls = loaders.get(suffix)
        if not loader_cls:
            raise ValueError(f"Unsupported file type: {suffix}")

        loader = loader_cls(file_path)
        docs = loader.load()

        # Attach original filename as metadata
        for doc in docs:
            doc.metadata["source_filename"] = filename

        return docs

    def ingest_document(self, file_path: str, filename: str) -> int:
        """Load, chunk, embed, and index a document. Returns chunk count."""
        raw_docs = self._load_document(file_path, filename)
        chunks = self.text_splitter.split_documents(raw_docs)

        logger.info(f"Split '{filename}' into {len(chunks)} chunks")

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        self.doc_stats.append({
            "filename": filename,
            "chunks": len(chunks),
            "pages": len(raw_docs)
        })

        return len(chunks)

    def _get_or_create_session(self, session_id: Optional[str]) -> tuple[str, ConversationBufferWindowMemory]:
        """Return existing or new conversation session."""
        if session_id and session_id in self.sessions:
            return session_id, self.sessions[session_id]

        new_id = session_id or str(uuid.uuid4())
        memory = ConversationBufferWindowMemory(
            k=5,
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        self.sessions[new_id] = memory
        return new_id, memory

    def query(self, question: str, session_id: Optional[str] = None, top_k: int = 4) -> dict:
        """Run a RAG query against the vector store."""
        session_id, memory = self._get_or_create_session(session_id)

        retriever = self.vectorstore.as_retriever(
            search_type="mmr",           # Maximal Marginal Relevance for diverse chunks
            search_kwargs={"k": top_k, "fetch_k": top_k * 3}
        )

        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=memory,
            combine_docs_chain_kwargs={"prompt": self.prompt},
            return_source_documents=True,
            verbose=False,
        )

        result = chain.invoke({"question": question})

        # Deduplicate and format source citations
        seen = set()
        sources = []
        for doc in result.get("source_documents", []):
            fname = doc.metadata.get("source_filename", "Unknown")
            page = doc.metadata.get("page", "—")
            key = f"{fname}:{page}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "filename": fname,
                    "page": page,
                    "excerpt": doc.page_content[:200] + "..."
                })

        return {
            "answer": result["answer"],
            "sources": sources,
            "session_id": session_id,
        }

    def is_ready(self) -> bool:
        return self.vectorstore is not None

    def reset(self):
        self.vectorstore = None
        self.sessions = {}
        self.doc_stats = []

    def get_stats(self) -> dict:
        return {
            "documents_indexed": len(self.doc_stats),
            "active_sessions": len(self.sessions),
            "documents": self.doc_stats,
        }
