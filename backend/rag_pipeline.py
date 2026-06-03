"""
RAG Pipeline — Core implementation
Uses LangChain + Groq/OpenAI + FAISS vector store
"""

import os
import uuid
import logging
from typing import Optional
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self):
        self.vectorstore = None
        self.sessions = {}
        self.doc_stats = []

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.llm = ChatOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            model=os.getenv("OPENAI_MODEL", "llama3-70b-8192"),
            temperature=0.0,
            max_tokens=1500,
        )

        self.embeddings = OpenAIEmbeddings(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="text-embedding-ada-002",
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an intelligent document assistant. "
                "Answer questions based strictly on the provided context. "
                "If the answer is not found say I could not find that information.\n\n"
                "Context:\n{context}"
            )),
            ("human", "{question}"),
        ])

    def _load_document(self, file_path, filename):
        suffix = Path(file_path).suffix.lower()
        loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": Docx2txtLoader,
        }
        loader_cls = loaders.get(suffix)
        if not loader_cls:
            raise ValueError(f"Unsupported file type: {suffix}")
        loader = loader_cls(file_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_filename"] = filename
        return docs

    def ingest_document(self, file_path, filename):
        raw_docs = self._load_document(file_path, filename)
        chunks = self.text_splitter.split_documents(raw_docs)
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
        self.doc_stats.append({"filename": filename, "chunks": len(chunks)})
        return len(chunks)

    def query(self, question, session_id=None, top_k=4):
        if session_id not in self.sessions:
            session_id = session_id or str(uuid.uuid4())
            self.sessions[session_id] = []

        retriever = self.vectorstore.as_retriever(search_kwargs={"k": top_k})
        retrieved_docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        chain = self.prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        self.sessions[session_id].append({"role": "human", "content": question})
        self.sessions[session_id].append({"role": "assistant", "content": answer})

        seen = set()
        sources = []
        for doc in retrieved_docs:
            fname = doc.metadata.get("source_filename", "Unknown")
            page = doc.metadata.get("page", "—")
            key = f"{fname}:{page}"
            if key not in seen:
                seen.add(key)
                sources.append({"filename": fname, "page": page, "excerpt": doc.page_content[:200] + "..."})

        return {"answer": answer, "sources": sources, "session_id": session_id}

    def is_ready(self):
        return self.vectorstore is not None

    def reset(self):
        self.vectorstore = None
        self.sessions = {}
        self.doc_stats = []

    def get_stats(self):
        return {"documents_indexed": len(self.doc_stats), "active_sessions": len(self.sessions), "documents": self.doc_stats}