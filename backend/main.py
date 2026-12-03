import gc
import io
import uuid
from typing import Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader

from contracts_data import SAMPLE_CONTRACTS
from rag_graph import build_faiss_index, run_contract_qa, run_risk_audit

app = FastAPI(title="Legal Buddy — Contract RAG Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

CONTRACT_STORE: Dict[str, Dict[str, Any]] = {}
_SAMPLES_LOADED = False


def index_contract(contract_id: str, title: str, category: str, parties: str, effective_date: str, summary: str, text: str):
    vectorstore, docs = build_faiss_index(contract_id, title, text)
    clauses = [
        {
            "clause_id": d.metadata["clause_id"],
            "header": d.metadata["clause_header"],
            "content": d.page_content,
        }
        for d in docs
    ]
    CONTRACT_STORE[contract_id] = {
        "id": contract_id,
        "title": title,
        "category": category,
        "parties": parties,
        "effective_date": effective_date,
        "summary": summary,
        "text": text,
        "clauses": clauses,
        "vectorstore": vectorstore,
    }
    gc.collect()


def ensure_samples_indexed():
    global _SAMPLES_LOADED
    if _SAMPLES_LOADED:
        return
    for item in SAMPLE_CONTRACTS:
        if item["id"] not in CONTRACT_STORE:
            index_contract(
                contract_id=item["id"],
                title=item["title"],
                category=item["category"],
                parties=item["parties"],
                effective_date=item["effective_date"],
                summary=item["summary"],
                text=item["text"],
            )
    _SAMPLES_LOADED = True


class QueryRequest(BaseModel):
    contract_id: str
    question: str


class AuditRequest(BaseModel):
    contract_id: str


@app.get("/")
def root():
    return {"status": "ok", "service": "Legal Buddy API"}


@app.get("/api/health")
def health():
    return {"status": "online", "indexed_contracts": len(CONTRACT_STORE)}


@app.get("/api/contracts")
def list_contracts():
    ensure_samples_indexed()
    return [
        {
            "id": c["id"],
            "title": c["title"],
            "category": c["category"],
            "parties": c["parties"],
            "effective_date": c["effective_date"],
            "summary": c["summary"],
            "clause_count": len(c["clauses"]),
        }
        for c in CONTRACT_STORE.values()
    ]


@app.get("/api/contracts/{contract_id}")
def get_contract(contract_id: str):
    ensure_samples_indexed()
    if contract_id not in CONTRACT_STORE:
        raise HTTPException(status_code=404, detail="Contract not found")
    c = CONTRACT_STORE[contract_id]
    return {
        "id": c["id"],
        "title": c["title"],
        "category": c["category"],
        "parties": c["parties"],
        "effective_date": c["effective_date"],
        "summary": c["summary"],
        "text": c["text"],
        "clauses": c["clauses"],
    }


@app.post("/api/upload")
async def upload_contract(file: UploadFile = File(...)):
    ensure_samples_indexed()
    content_bytes = await file.read()
    filename = file.filename or "Uploaded_Contract.txt"

    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content_bytes))
        extracted_text = "\n\n".join([page.extract_text() or "" for page in reader.pages]).strip()
    else:
        extracted_text = content_bytes.decode("utf-8", errors="ignore").strip()

    if len(extracted_text) < 40:
        raise HTTPException(status_code=400, detail="Could not extract readable text from file.")

    new_id = f"custom-{uuid.uuid4().hex[:8]}"
    title = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
    index_contract(
        contract_id=new_id,
        title=title,
        category="Uploaded Contract",
        parties="Uploaded Document Parties",
        effective_date="2026-12-03",
        summary=f"Custom uploaded contract ({len(extracted_text)} characters) indexed into FAISS.",
        text=extracted_text,
    )
    return {"id": new_id, "title": title, "message": "Contract indexed into FAISS successfully!"}


@app.post("/api/ask")
def ask_contract(req: QueryRequest):
    ensure_samples_indexed()
    if req.contract_id not in CONTRACT_STORE:
        raise HTTPException(status_code=404, detail="Contract not found")
    vs = CONTRACT_STORE[req.contract_id]["vectorstore"]
    return run_contract_qa(vs, req.question)


@app.post("/api/audit")
def audit_contract(req: AuditRequest):
    ensure_samples_indexed()
    if req.contract_id not in CONTRACT_STORE:
        raise HTTPException(status_code=404, detail="Contract not found")
    c = CONTRACT_STORE[req.contract_id]
    return run_risk_audit(c["title"], c["text"])