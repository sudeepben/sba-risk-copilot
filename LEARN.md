# Build-and-Learn Sprint (7 days)

How to use this guide: for each day, **run** the commands, **read** the listed files (the comments marked `LEARN:` explain the concepts), answer the **check yourself** questions out loud or in writing, and save your answers. Those answers become your interview script.

If you can explain a line of code, you own it. If you can't, ask me about that line.

---

## Day 0: See it all work (about 30 minutes)

Run the whole pipeline on fake data before the real download finishes:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.synthetic
python -m src.features.build_features
python -m src.models.train
uvicorn src.api.main:app --reload       # open http://127.0.0.1:8000/docs and try /score
pytest -q
```

The numbers from fake data are meaningless. The point is that you've seen every piece run once.

---

## Day 1: Data (pandas, APIs, files)

**Run:** `python -m src.data.download`, then `python -m src.data.make_dataset`
**Read:** `src/config.py`, `src/data/download.py`, `src/data/make_dataset.py`, `src/utils/io.py`
**Explore in a notebook** (`notebooks/01_eda.ipynb`, create it yourself):
- default rate by `approvalfiscalyear` (plot it, and find 2008)
- default rate by business age, loan term bucket, NAICS sector, and 7(a) vs 504

**Check yourself**
1. Why do we drop loans with status EXEMPT or COMMIT instead of labeling them 0?
2. What does `low_memory=False` fix?
3. Why is Parquet better than CSV for the cleaned data?

---

## Day 2: Features and leakage

**Run:** `python -m src.features.build_features`
**Read:** `src/features/build_features.py`

**Check yourself**
1. Name three columns that would leak the outcome, and explain why each one does.
2. Why does `FeatureBuilder.fit` only see training data?
3. Why log-transform the loan amount? Which model needs it more, logistic regression or XGBoost?
4. Why split by year instead of randomly?

**Try:** add one new feature, such as `loan_per_job = gross / jobs`. Retrain and see whether validation AUC moves.

---

## Day 3: Models, metrics and MLflow

**Run:** `python -m src.models.train --tune 8`, then `mlflow ui`
**Read:** `src/models/train.py`, `src/models/evaluate.py`, `src/utils/tracking.py`

**Check yourself**
1. Explain ROC AUC to a non-technical loan officer in one sentence.
2. Why compare PR AUC to the base default rate?
3. What does early stopping protect against?
4. Why do we touch the test set exactly once?

**Write down:** your real test AUC for both models. These replace the numbers on your resume.

---

## Day 4: SHAP

**Run:** `python -m src.explain.global_shap`, then open `reports/shap_beeswarm.png`
**Read:** `src/explain/global_shap.py`, `src/models/predict.py`

**Check yourself**
1. What is the difference between local and global explanations?
2. A loan's "Business age" SHAP value is +0.4. What does that mean in plain English?
3. Pick the top three features from your plot and give a business reason for each one.

---

## Day 5: RAG agent

**Do:** download the current SOP 50 10 PDF from sba.gov into `docs/sba_guidelines/`
**Run:** `pip install -r requirements-rag.txt`, then `python -m src.rag.ingest`
**Read:** `src/rag/ingest.py`, `src/rag/explainer.py`

**Check yourself**
1. Walk through load → split → embed → store → retrieve → generate.
2. Why use chunk overlap?
3. What makes this explanation "grounded" and auditable instead of hallucinated?
4. Why does the prompt forbid the LLM from approving or declining loans?

---

## Day 6: API and UI

**Run:** `uvicorn src.api.main:app --reload` and `streamlit run src/app/streamlit_app.py`
**Read:** `src/api/main.py`, `src/app/streamlit_app.py`

**Check yourself**
1. What happens when someone sends `gross_approval: -5`? Which line handles it?
2. Why load the model in `lifespan` instead of inside `/score`?
3. Why does the UI call the API instead of loading the model itself?

**Measure:** note `total_latency_ms` across 10 requests. That's your real "lookup time" number.

---

## Day 7: Docker, CI and shipping

**Run:** `docker compose up --build`, then push to GitHub and watch the Actions tab go green
**Read:** `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `tests/test_pipeline.py`

**Check yourself**
1. Why copy `requirements.txt` before copying the code in the Dockerfile?
2. Why do the CI tests use synthetic data?
3. How does the `ui` container find the `api` container?

**Ship:**
- Fill in the Results table in `README.md`
- Add screenshots or a GIF of the Streamlit UI
- Update your resume bullets with **your** AUC, loan count and latency

---

## Interview cheat sheet (fill in as you go)

- **Problem:**
- **Data and label:**
- **Hardest bug or decision:**
- **Result vs baseline:**
- **What I'd do next:** (borrower financials, calibration, drift monitoring, fairness audit)
