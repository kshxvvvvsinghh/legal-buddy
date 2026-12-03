import os
import re
import json
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()

embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def get_llm():
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "gsk_your_actual_key_here":
        return None
    return ChatGroq(
        api_key=api_key,
        model="openai/gpt-oss-20b",
        temperature=0.1,
        max_tokens=1800,
    )


def chunk_contract_by_clauses(contract_id: str, title: str, text: str) -> List[Document]:
    """Splits contracts & Indian Bare Acts along Section, Clause, or Constitutional Article boundaries."""
    pattern = r"(?=\n?\s*(?:SECTION|ARTICLE|CLAUSE|PART|SCHEDULE)\s+[0-9IVXLCDM]+[\.\:\-\s]|\n\s*\d+\.\d+\s+[A-Z]|\n\s*\d+\.\s+[A-Z][a-z]+)"
    raw_parts = [p.strip() for p in re.split(pattern, text, flags=re.IGNORECASE) if p.strip()]

    # Fallback chunking if a PDF lacks clear headings
    if len(raw_parts) <= 1 and len(text) > 1500:
        raw_parts = [text[i : i + 1200].strip() for i in range(0, len(text), 1100)]

    docs: List[Document] = []
    for idx, part in enumerate(raw_parts):
        first_line = part.splitlines()[0].strip() if part.splitlines() else f"Clause {idx + 1}"
        clause_label = first_line[:90]
        docs.append(
            Document(
                page_content=part,
                metadata={
                    "contract_id": contract_id,
                    "title": title,
                    "clause_id": f"C{idx + 1}",
                    "clause_header": clause_label,
                },
            )
        )

    if not docs:
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "contract_id": contract_id,
                    "title": title,
                    "clause_id": "C1",
                    "clause_header": "Full Document",
                },
            )
        )
    return docs


def build_faiss_index(contract_id: str, title: str, text: str):
    docs = chunk_contract_by_clauses(contract_id, title, text)
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore, docs


class AgentState(TypedDict):
    question: str
    search_query: str
    retry_count: int
    retrieved_docs: List[Dict[str, Any]]
    relevance_score: str
    trace: List[str]
    answer: str
    citations: List[Dict[str, str]]
    vectorstore: Any


def retrieve_node(state: AgentState) -> Dict[str, Any]:
    vs = state["vectorstore"]
    query = state["search_query"]
    results = vs.similarity_search_with_score(query, k=4)

    formatted_docs = []
    for doc, score in results:
        formatted_docs.append(
            {
                "clause_id": doc.metadata.get("clause_id", "C1"),
                "clause_header": doc.metadata.get("clause_header", "Section"),
                "content": doc.page_content,
                "distance": round(float(score), 4),
            }
        )

    step_msg = f"FAISS Semantic Search retrieved {len(formatted_docs)} sections for: '{query}'"
    return {
        "retrieved_docs": formatted_docs,
        "trace": state["trace"] + [step_msg],
    }


def grade_relevance_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()
    docs = state["retrieved_docs"]
    if not docs:
        return {
            "relevance_score": "low",
            "trace": state["trace"] + ["Relevance Grader: No matching document sections."],
        }

    best_dist = min(d["distance"] for d in docs)
    if llm is None:
        grade = "high" if best_dist < 1.45 or state["retry_count"] >= 1 else "low"
        return {
            "relevance_score": grade,
            "trace": state["trace"] + [f"Relevance Grader (Distance {best_dist}): {grade.upper()}"],
        }

    context_preview = "\n\n".join([f"[{d['clause_id']}] {d['content'][:350]}" for d in docs])
    prompt = (
        f"You are a legal retrieval grader. Does the retrieved legal context contain information "
        f"relevant to the user's question? Reply with ONLY 'yes' or 'no'.\n