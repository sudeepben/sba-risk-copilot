"""
Step 7a - REST API.

Run:  uvicorn src.api.main:app --reload
Docs: http://127.0.0.1:8000/docs   (interactive - try requests in the browser)

LEARN:
- FastAPI turns type-hinted Python functions into web endpoints.
- Pydantic models (`LoanApplication`) validate incoming JSON: a negative loan
  amount or a missing field is rejected with a clear 422 error before your
  code even runs.
- `lifespan` runs once at startup: we load the model a single time instead of
  on every request (loading takes ~1s; scoring takes milliseconds).
- Endpoints:
    GET  /health    is the service up and is a model loaded?
    POST /score     probability + risk band + top SHAP drivers
    POST /explain   all of the above + grounded plain-English rationale
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

STATE: dict = {}


class LoanApplication(BaseModel):
    program_type: Literal["7A", "504"] = "7A"
    gross_approval: float = Field(..., gt=0, description="Approved loan amount, USD")
    sba_guaranteed_approval: Optional[float] = Field(None, ge=0, description="SBA-guaranteed portion (7(a) only)")
    third_party_dollars: Optional[float] = Field(None, ge=0, description="Third-party lender amount (504 only)")
    term_in_months: int = Field(..., gt=0, le=480)
    initial_interest_rate: Optional[float] = Field(None, ge=0, le=30)
    fixed_or_variable: Optional[Literal["F", "V"]] = None
    naics_code: Optional[str] = Field(None, description="6-digit NAICS industry code, e.g. 722511")
    business_type: Optional[str] = Field(None, description="CORPORATION, INDIVIDUAL or PARTNERSHIP")
    business_age: Optional[str] = Field(None, description="e.g. 'Existing or more than 2 years old', 'Startup'")
    franchise_code: Optional[str] = None
    project_state: Optional[str] = Field(None, min_length=2, max_length=2)
    lender_state: Optional[str] = Field(None, min_length=2, max_length=2)
    jobs_supported: Optional[int] = Field(None, ge=0)
    revolver: bool = False
    subprogram: Optional[str] = None
    delivery_method: Optional[str] = None

    model_config = {"json_schema_extra": {"example": {
        "program_type": "7A", "gross_approval": 350000, "sba_guaranteed_approval": 262500,
        "term_in_months": 120, "initial_interest_rate": 9.5, "fixed_or_variable": "V",
        "naics_code": "722511", "business_type": "CORPORATION",
        "business_age": "New Business or 2 years or less", "project_state": "CO",
        "lender_state": "CO", "jobs_supported": 12,
    }}}

    def to_raw(self) -> dict:
        """Map API field names onto the FOIA column names the FeatureBuilder expects."""
        return {
            "program_type": self.program_type,
            "grossapproval": self.gross_approval,
            "sbaguaranteedapproval": self.sba_guaranteed_approval,
            "thirdpartydollars": self.third_party_dollars,
            "terminmonths": self.term_in_months,
            "initialinterestrate": self.initial_interest_rate,
            "fixedorvariableinterestind": self.fixed_or_variable,
            "naicscode": self.naics_code,
            "businesstype": self.business_type,
            "businessage": self.business_age,
            "franchisecode": self.franchise_code,
            "projectstate": self.project_state,
            "bankstate": self.lender_state if self.program_type == "7A" else None,
            "cdcstate": self.lender_state if self.program_type == "504" else None,
            "jobssupported": self.jobs_supported,
            "revolverstatus": 1 if self.revolver else 0,
            "subpgmdesc": self.subprogram,
            "deliverymethod": self.delivery_method,
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    from src.models.predict import RiskScorer
    try:
        STATE["scorer"] = RiskScorer()
    except Exception as e:  # model not trained yet
        STATE["load_error"] = str(e)
    try:
        from src.rag.explainer import UnderwritingExplainer
        STATE["explainer"] = UnderwritingExplainer()
    except Exception as e:  # RAG deps or index missing - /score still works
        STATE["explainer_error"] = str(e)
    yield
    STATE.clear()


app = FastAPI(title="SBA Loan Default Risk & Underwriting Copilot", version="1.0", lifespan=lifespan)


def _scorer():
    if "scorer" not in STATE:
        raise HTTPException(503, f"Model not loaded: {STATE.get('load_error', 'unknown')}")
    return STATE["scorer"]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "scorer" in STATE,
        "explainer": getattr(STATE.get("explainer"), "llm_name", None),
        "guidelines_indexed": getattr(STATE.get("explainer"), "store", None) is not None,
    }


@app.post("/score")
def score(loan: LoanApplication):
    result = _scorer().score(loan.to_raw())
    return asdict(result)


@app.post("/explain")
def explain(loan: LoanApplication):
    start = time.perf_counter()
    result = _scorer().score(loan.to_raw())
    explainer = STATE.get("explainer")
    if explainer is None:
        raise HTTPException(503, f"Explainer unavailable: {STATE.get('explainer_error')}")
    exp = explainer.explain(result)
    return {
        **asdict(result),
        "rationale": exp.rationale,
        "citations": [asdict(c) for c in exp.citations],
        "generated_by": exp.generated_by,
        "total_latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }
