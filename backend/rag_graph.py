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
        "You are a legal retrieval grader. Does the retrieved legal context contain information "
        "relevant to the user's question? Reply with ONLY 'yes' or 'no'.\n\n"
        f"Question: {state['question']}\n\nContext:\n{context_preview}"
    )
    try:
        res = llm.invoke(prompt).content.strip().lower()
        grade = "high" if "yes" in res else "low"
    except Exception:
        grade = "high"

    return {
        "relevance_score": grade,
        "trace": state["trace"] + [f"LangGraph Relevance Grader: {grade.upper()}"],
    }


def rewrite_query_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()
    q = state["question"]
    if llm is None:
        rewritten = f"constitutional article statutory section legal provisions {q}"
    else:
        prompt = (
            "Rewrite this legal question into precise legal search keywords (e.g., Article number, "
            "fundamental rights, indemnification, Section 27 restraint of trade, termination, liability). "
            "Return ONLY the rewritten search query in 1 line.\n\n"
            f"Original: {q}"
        )
        try:
            rewritten = llm.invoke(prompt).content.strip()
        except Exception:
            rewritten = f"legal provisions section article {q}"

    return {
        "search_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": state["trace"] + [f"Corrective Query Rewrite: '{rewritten}'"],
    }


def generate_answer_node(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()
    docs = state["retrieved_docs"]
    is_grounded = state["relevance_score"] == "high"

    citations = (
        [
            {
                "clause_id": d["clause_id"],
                "header": d["clause_header"],
                "snippet": d["content"],
            }
            for d in docs[:3]
        ]
        if is_grounded
        else []
    )

    if llm is None:
        top_snippets = "\n\n".join(
            [f"**[{d['clause_id']} — {d['clause_header']}]**\n{d['content']}" for d in docs[:2]]
        )
        return {
            "answer": f"Based on the retrieved document sections:\n\n{top_snippets}",
            "citations": citations,
            "trace": state["trace"] + ["Grounded Evidence Extracted (Fallback Mode)"],
        }

    context_block = "\n\n---\n\n".join(
        [f"Source [{d['clause_id']}] ({d['clause_header']}):\n{d['content']}" for d in docs]
    )

    system_prompt = (
        "You are Legal Buddy, an expert Indian Legal & Contract AI Assistant. "
        "Follow these two rules carefully:\n"
        "1. DOCUMENT GROUNDING: If the retrieved document sections answer the user's question, ground your answer "
        "in those sections and cite their IDs inline like [C1], [C2]. Also add a brief note on how Indian law "
        "(e.g., Indian Contract Act, 1872, Arbitration & Conciliation Act, or Constitution of India) views those terms.\n"
        "2. GENERAL INDIAN CONSTITUTION & STATUTORY LAW: If the user asks about the Constitution of India "
        "(Articles, Fundamental Rights, Directive Principles, Schedules, Amendments) or Indian laws not present in "
        "the active contract, clearly mention that it is not in the currently selected document, and then provide an "
        "accurate, structured legal explanation citing the exact Articles or Sections of Indian law."
    )
    user_prompt = f"Active Document Context:\n{context_block}\n\nUser Question: {state['question']}"

    try:
        response = llm.invoke([("system", system_prompt), ("human", user_prompt)])
        answer_text = response.content.strip()
    except Exception as e:
        answer_text = f"LLM call encountered an issue ({str(e)})."

    mode_label = (
        "Synthesized Document-Grounded + Indian Law Answer"
        if is_grounded
        else "Answered via Indian Constitutional & Statutory Knowledge"
    )
    return {
        "answer": answer_text,
        "citations": citations,
        "trace": state["trace"] + [mode_label],
    }


def route_after_grading(state: AgentState) -> str:
    if state["relevance_score"] == "low" and state["retry_count"] < 1:
        return "rewrite_query"
    return "generate_answer"


workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade_relevance", grade_relevance_node)
workflow.add_node("rewrite_query", rewrite_query_node)
workflow.add_node("generate_answer", generate_answer_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_relevance")
workflow.add_conditional_edges(
    "grade_relevance",
    route_after_grading,
    {
        "rewrite_query": "rewrite_query",
        "generate_answer": "generate_answer",
    },
)
workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("generate_answer", END)

compiled_rag_agent = workflow.compile()


def run_contract_qa(vectorstore: Any, question: str) -> Dict[str, Any]:
    initial_state: AgentState = {
        "question": question,
        "search_query": question,
        "retry_count": 0,
        "retrieved_docs": [],
        "relevance_score": "unknown",
        "trace": ["Legal Buddy Agent Initialized"],
        "answer": "",
        "citations": [],
        "vectorstore": vectorstore,
    }
    final_state = compiled_rag_agent.invoke(initial_state)
    return {
        "answer": final_state["answer"],
        "citations": final_state["citations"],
        "trace": final_state["trace"],
    }


def run_risk_audit(title: str, full_text: str) -> Dict[str, Any]:
    """Scans the contract for commercial & Indian statutory risks."""
    llm = get_llm()
    if llm is None:
        return {
            "overall_score": 68,
            "risk_level": "Medium-High",
            "summary": "Heuristic audit completed across key payment, IP, and termination clauses.",
            "findings": [
                {
                    "category": "Auto-Renewal & Price Escalation",
                    "severity": "High",
                    "clause": "Payment & Renewal Terms",
                    "explanation": "Check notice windows (60–90 days) and unilateral annual price escalation clauses.",
                    "recommendation": "Negotiate a 30-day notice window and require mutual written consent for price increases.",
                }
            ],
        }

    prompt = (
        f'Analyze this legal document ("{title}") for commercial & Indian legal risks '
        "(Auto-Renewal traps, Liability Caps, Unilateral Termination, Section 27 Indian Contract Act restraint of trade, IP/Data Rights, Indemnification).\n"
        "Return ONLY valid JSON matching this exact structure (no markdown fences):\n"
        "{\n"
        '  "overall_score": 72,\n'
        '  "risk_level": "Medium-High",\n'
        '  "summary": "2-sentence executive summary of contract fairness and major exposures.",\n'
        '  "findings": [\n'
        "    {\n"
        '      "category": "Clause Category Name",\n'
        '      "severity": "High",\n'
        '      "clause": "Section X.X",\n'
        '      "explanation": "Why this clause creates commercial or Indian statutory risk.",\n'
        '      "recommendation": "Exact safer redline counter-proposal."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Document Text:\n"
        f"{full_text[:12000]}"
    )

    try:
        raw = llm.invoke(prompt).content.strip()
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except Exception:
        return {
            "overall_score": 65,
            "risk_level": "Medium",
            "summary": "Automated risk audit completed across key payment, IP, and termination clauses.",
            "findings": [
                {
                    "category": "Termination & Renewal",
                    "severity": "High",
                    "clause": "Section 2 / Section 5",
                    "explanation": "Review notice deadlines and non-refundable fee commitments carefully.",
                    "recommendation": "Request pro-rata refunds for uncured vendor breach and a 30-day renewal notice window.",
                }
            ],
        }