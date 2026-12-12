# SBA Loan Default Risk & Underwriting Copilot

Predicts the probability that an SBA 7(a) or 504 small-business loan will be **charged off**, explains each score with **SHAP**, and grounds the explanation in **SBA underwriting guidelines** retrieved by a **LangChain RAG agent**, served through **FastAPI** + **Streamlit**, tracked in **MLflow**, containerized with **Docker** and tested in **GitHub Actions**.

```
SBA FOIA CSVs ─► clean & label ─► features ─► LogReg baseline ┐
 (data.sba.gov)   (PIF vs CHGOFF)  (no leakage)  XGBoost ───────┴► MLflow
                                                   │
 Loan application ─► FastAPI /score ─► probability + SHAP drivers
                          │
                          └─► /explain ─► retrieve SBA SOP passages (FAISS) ─► LLM rationale with page citations
                                                                                  │
                                                             Streamlit loan-officer UI
```

## Results

Fill in from `reports/metrics.json` after training on the real data:

| Model | Test ROC AUC | Test PR AUC | Brier |
|---|---|---|---|
| Logistic regression (baseline) | _ | _ | _ |
| XGBoost | _ | _ | _ |

Data: _N_ closed SBA loans (paid in full or charged off). Train FY1991–2010, validate FY2011–2013, test FY2014–2017.

## Key design decisions

- **Only loans with a known outcome.** Active, cancelled and exempt loans are dropped. Counting active loans as "good" would bias the model.
- **No leakage.** Charge-off date and amount, paid-in-full date, disbursement date, secondary-market sale and loan status are never features (see `LEAKAGE_COLUMNS` and the test that enforces it).
- **Out-of-time split.** Train on older loans, test on newer ones, the way a lender would actually use the model.
- **One feature pipeline for training and serving.** `FeatureBuilder` is fitted once and saved, so the API transforms inputs exactly as in training.
- **Explanations are evidence, not decisions.** The agent cites SOP pages and never approves or declines a loan.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-rag.txt

python -m src.data.download          # ~1 GB from data.sba.gov
python -m src.data.make_dataset
python -m src.features.build_features
python -m src.models.train --tune 8
python -m src.explain.global_shap
# put the SBA SOP 50 10 PDF in docs/sba_guidelines/, then:
python -m src.rag.ingest

uvicorn src.api.main:app --reload                 # http://127.0.0.1:8000/docs
streamlit run src/app/streamlit_app.py            # http://localhost:8501
mlflow ui                                         # http://127.0.0.1:5000
```

Optional LLM rationale: `export ANTHROPIC_API_KEY=...`. Without a key, the explainer uses a template plus the retrieved passages.

Docker: `docker compose up --build` (train the model and build the vector store first).

## Limitations

- Public FOIA data has no borrower financials (credit score, DSCR, collateral), so it measures **structural** risk only.
- Recent cohorts are mostly unresolved, so the newest test year is 2017.
- Default rates shift with the economy (e.g. 2008). Retrain and monitor before any real use.
