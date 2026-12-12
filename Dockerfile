# One image runs both the API and the Streamlit UI (docker-compose picks the command).
#
# LEARN: each line is a "layer" that Docker caches. We copy requirements and
# install them BEFORE copying the code, so editing a .py file doesn't force a
# slow reinstall of every package.
FROM python:3.11-slim

# libgomp1 = OpenMP runtime that XGBoost needs for multi-threading
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt requirements-rag.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-rag.txt

COPY src/ src/
# Trained artefacts (create them with `make train` and `make rag` first)
COPY models/ models/
COPY vectorstore/ vectorstore/

EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
