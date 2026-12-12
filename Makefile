# Shortcuts:  make setup  ->  make data  ->  make features  ->  make train  ->  make shap  ->  make rag  ->  make api / make ui
# (Windows without `make`: run the command on the line under each target directly.)
PY = python

setup:
	$(PY) -m pip install -r requirements.txt -r requirements-rag.txt

data:
	$(PY) -m src.data.download
	$(PY) -m src.data.make_dataset

demo-data:
	$(PY) -m src.data.synthetic

features:
	$(PY) -m src.features.build_features

train:
	$(PY) -m src.models.train --tune 8

shap:
	$(PY) -m src.explain.global_shap

rag:
	$(PY) -m src.rag.ingest

api:
	uvicorn src.api.main:app --reload

ui:
	streamlit run src/app/streamlit_app.py

mlflow:
	mlflow ui

test:
	ruff check src tests
	pytest -q

docker:
	docker compose up --build

.PHONY: setup data demo-data features train shap rag api ui mlflow test docker
