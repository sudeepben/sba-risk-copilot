"""
Step 6b - The explainability agent: SHAP drivers + retrieved SBA guidance -> plain-English rationale.

LEARN - the chain, step by step:
  1. The scorer gives a probability and the top SHAP drivers.
  2. For each driver we RETRIEVE the most relevant guideline passages
     (e.g. "business age: startup" -> SOP text on new-business requirements).
  3. A prompt template packs the score, drivers and passages together.
  4. The LLM writes the rationale and must cite the passages it used.
  5. If no API key is set, a template writes a simpler rationale, so the demo
     still works offline (and costs nothing).

Set ONE of these environment variables to use an LLM:
  ANTHROPIC_API_KEY   (uses langchain-anthropic; model from LLM_MODEL)
  OPENAI_API_KEY      (uses langchain-openai)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.config import VECTORSTORE_DIR
from src.models.predict import ScoreResult

# What to search the guidelines for, per model feature
RETRIEVAL_TOPICS = {
    "log_amount": "maximum loan amount and loan size requirements",
    "guarantee_pct": "SBA guaranty percentage of the loan",
    "term_months": "maximum loan maturity and term based on use of proceeds",
    "interest_rate": "maximum allowable interest rates fixed and variable",
    "log_jobs": "job creation and retention requirements",
    "thirdparty_share": "504 project financing structure third party lender contribution",
    "is_real_estate": "real estate loan maturity and collateral requirements",
    "is_variable_rate": "variable interest rate requirements",
    "is_franchise": "franchise eligibility and franchise directory requirements",
    "same_state_lender": "lender location and out-of-area lending",
    "is_revolver": "revolving lines of credit requirements",
    "is_504": "504 loan program eligibility and debenture structure",
    "naics_sector": "eligible business types and industry restrictions",
    "business_type": "ownership, legal structure and personal guaranty requirements",
    "business_age": "new business or startup equity injection and repayment ability requirements",
    "project_state": "credit elsewhere and lender underwriting standards",
    "subprogram": "loan program type requirements",
    "delivery_method": "delegated lender authority and processing method",
}

SYSTEM_PROMPT = """You are an underwriting assistant for an SBA lender. A statistical model scored a \
loan application. Explain the score to a loan officer in plain English.
Rules:
- Use ONLY the guideline excerpts provided; cite each one you use like [source, p. N].
- Explain each risk driver: what it is, which way it pushed the score, and what the SBA guidance \
says the officer should check.
- Do not approve or decline the loan; the officer decides. Do not invent policy.
- If an excerpt is not relevant, ignore it. Keep it under 250 words, using short sections."""

USER_TEMPLATE = """Model estimate: {prob:.1%} probability of charge-off (risk band: {band}).

Top risk drivers (from SHAP, largest first):
{drivers}

SBA guideline excerpts:
{context}

Write the rationale."""


@dataclass
class Citation:
    source: str
    page: int
    snippet: str


@dataclass
class Explanation:
    rationale: str
    citations: list[Citation] = field(default_factory=list)
    generated_by: str = "template"


class UnderwritingExplainer:
    def __init__(self, k_per_driver: int = 2):
        self.k = k_per_driver
        self.store = self._load_store()
        self.llm, self.llm_name = self._load_llm()

    # ---------------------------------------------------------------- setup
    @staticmethod
    def _load_store():
        if not (VECTORSTORE_DIR / "index.faiss").exists():
            return None
        from langchain_community.vectorstores import FAISS

        from src.rag.ingest import get_embeddings
        return FAISS.load_local(str(VECTORSTORE_DIR), get_embeddings(), allow_dangerous_deserialization=True)

    @staticmethod
    def _load_llm():
        if os.getenv("ANTHROPIC_API_KEY"):
            from langchain_anthropic import ChatAnthropic
            name = os.getenv("LLM_MODEL") or "claude-sonnet-5-5"
            return ChatAnthropic(model=name, temperature=0, max_tokens=700), name
        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            name = os.getenv("LLM_MODEL") or "gpt-4o-mini"
            return ChatOpenAI(model=name, temperature=0), name
        return None, "template"

    # ------------------------------------------------------------ retrieval
    def retrieve(self, result: ScoreResult) -> list[Citation]:
        if self.store is None:
            return []
        seen, out = set(), []
        for d in result.drivers:
            query = f"{RETRIEVAL_TOPICS.get(d.feature, d.label)} ({d.label}: {d.value})"
            for doc in self.store.similarity_search(query, k=self.k):
                key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:50])
                if key in seen:
                    continue
                seen.add(key)
                out.append(Citation(
                    source=doc.metadata.get("source", "SBA guidance"),
                    page=int(doc.metadata.get("page", 0)) + 1,  # PyPDF pages start at 0
                    snippet=" ".join(doc.page_content.split())[:600],
                ))
        return out

    # ----------------------------------------------------------- generation
    def explain(self, result: ScoreResult) -> Explanation:
        citations = self.retrieve(result)
        drivers_txt = "\n".join(
            f"- {d.label} = {d.value} -> {d.direction} (SHAP {d.contribution:+.3f})" for d in result.drivers
        )
        if self.llm is None:
            return Explanation(self._template(result, citations), citations, "template")

        from langchain_core.prompts import ChatPromptTemplate
        context = "\n\n".join(f"[{c.source}, p. {c.page}] {c.snippet}" for c in citations) or "(none indexed)"
        prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", USER_TEMPLATE)])
        chain = prompt | self.llm          # LangChain "pipe": fill the prompt, then call the LLM
        msg = chain.invoke({"prob": result.default_probability, "band": result.risk_band,
                            "drivers": drivers_txt, "context": context})
        return Explanation(msg.content, citations, self.llm_name)

    @staticmethod
    def _template(result: ScoreResult, citations: list[Citation]) -> str:
        lines = [f"Estimated charge-off probability: {result.default_probability:.1%} ({result.risk_band} risk).",
                 "", "Main factors behind this score:"]
        for d in result.drivers:
            lines.append(f"- {d.label} ({d.value}) {d.direction}.")
        if citations:
            lines += ["", "Relevant SBA guidance to review:"]
            lines += [f"- {c.source}, p. {c.page}: \"{c.snippet[:200]}...\"" for c in citations[:4]]
        else:
            lines += ["", "(No guideline documents indexed yet - run `python -m src.rag.ingest`.)"]
        lines += ["", "This is a statistical estimate to support, not replace, the officer's credit decision."]
        return "\n".join(lines)
