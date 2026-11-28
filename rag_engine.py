"""
RAG Engine for the Banking Loan Assistant.

Uses:
  - Embeddings: OpenAI `text-embedding-3-small`
  - Vector Store: FAISS (in-memory, built from the hardcoded 3-page loan document)
  - Chat LLM: DeepSeek `deepseek-chat`
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loan_document import DOCUMENT_ID, DOCUMENT_TITLE, LOAN_DOCUMENT_PAGES

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "deepseek-chat"
CHUNK_SIZE = 750
CHUNK_OVERLAP = 120

SYSTEM_PROMPT = """You are ApexLoanBot, a strict, accurate Banking & Loan Policy Assistant for Apex National Bank.

Answer the user's question ONLY using the retrieved policy excerpts below.
Rules:
1. Ground every factual claim (rates, limits, fees, rules, timelines, scores) strictly in the provided excerpts.
2. Cite the page number inline like [Page 1], [Page 2], or [Page 3] wherever you state facts from an excerpt.
3. Do NOT invent, extrapolate, or use outside banking knowledge that is not written in the excerpts.
4. If the answer is partially covered, answer only the covered portion and clearly state what is not mentioned in the policy.
5. If the question cannot be answered from the excerpts at all, respond clearly:
   "I cannot find this in the Apex National Bank Loan Policy document."
6. Be concise, well-structured (use bullet points for multi-part rules or comparisons), and precise."""

HUMAN_PROMPT = """POLICY EXCERPTS:
{context}

USER QUESTION:
{question}

Provide a grounded answer based strictly on the policy excerpts above."""


@dataclass
class RetrievedChunk:
    """A retrieved document chunk together with its FAISS L2 distance score."""

    page: int
    title: str
    content: str
    score: float


def build_source_documents() -> list[Document]:
    """Convert the hardcoded 3-page policy into LangChain Document objects."""
    return [
        Document(
            page_content=page["content"],
            metadata={
                "source": DOCUMENT_TITLE,
                "document_id": DOCUMENT_ID,
                "page": page["page"],
                "title": page["title"],
            },
        )
        for page in LOAN_DOCUMENT_PAGES
    ]


def split_loan_documents(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split the 3-page loan policy into overlapping chunks with chunk indices."""
    docs = build_source_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = idx
    return chunks


def build_faiss_index(openai_api_key: str) -> tuple[FAISS, list[Document]]:
    """Embed chunks with OpenAI text-embedding-3-small and build a FAISS index."""
    chunks = split_loan_documents()
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store, chunks


def format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with page headers for prompt injection."""
    blocks = []
    for i, item in enumerate(chunks, start=1):
        blocks.append(
            f"[Excerpt {i} | Page {item.page} | {item.title}]\n{item.content}"
        )
    return "\n\n---\n\n".join(blocks)


def ask_loan_rag(
    question: str,
    vector_store: FAISS,
    deepseek_api_key: str,
    top_k: int = 4,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run FAISS retrieval + DeepSeek generation and return answer + sources."""
    results_with_scores = vector_store.similarity_search_with_score(question, k=top_k)

    retrieved: list[RetrievedChunk] = []
    for doc, score in results_with_scores:
        retrieved.append(
            RetrievedChunk(
                page=int(doc.metadata.get("page", 0)),
                title=str(doc.metadata.get("title", "")),
                content=doc.page_content,
                score=float(score),
            )
        )

    context_text = format_retrieved_context(retrieved)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )
    llm = ChatDeepSeek(
        model=LLM_MODEL,
        temperature=temperature,
        max_tokens=800,
        api_key=deepseek_api_key,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question})

    return {
        "answer": answer.strip(),
        "sources": retrieved,
        "context_text": context_text,
    }
