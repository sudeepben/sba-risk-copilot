"""
Step 6a - Build the searchable knowledge base of SBA underwriting guidelines.

Before running: download the current SBA SOP 50 10 ("Lender and Development
Company Loan Programs") PDF from sba.gov and put it in docs/sba_guidelines/.
Any other SBA policy PDFs you add there get indexed too.

Run:  python -m src.rag.ingest

LEARN - how RAG (Retrieval-Augmented Generation) works:
  1. LOAD   the PDF into text, page by page.
  2. SPLIT  it into ~1,000-character chunks with some overlap, so each chunk
            is small enough to be precise but keeps its surrounding context.
  3. EMBED  each chunk: a small neural model turns text into a vector of
            numbers where similar meanings land close together.
  4. STORE  the vectors in FAISS, a fast nearest-neighbour index.
At question time we embed the question, pull the closest chunks, and give
them to the LLM as evidence. The LLM then answers FROM the documents
instead of from memory - that's what makes the rationale "grounded" and
auditable (we can show which page it came from).
"""
from src.config import GUIDELINES_DIR, VECTORSTORE_DIR

EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small, fast, runs on CPU, no API key


def get_embeddings():
    from langchain_community.embeddings import FastEmbedEmbeddings
    return FastEmbedEmbeddings(model_name=EMBED_MODEL)


def main() -> None:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pdfs = sorted(GUIDELINES_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"Put SBA guideline PDFs in {GUIDELINES_DIR} first.")

    docs = []
    for pdf in pdfs:
        pages = PyPDFLoader(str(pdf)).load()
        for p in pages:
            p.metadata["source"] = pdf.name
        docs.extend(pages)
        print(f"  loaded {pdf.name}: {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"  {len(chunks):,} chunks -> embedding (first run downloads a ~100 MB model)")

    store = FAISS.from_documents(chunks, get_embeddings())
    store.save_local(str(VECTORSTORE_DIR))
    print(f"Saved vector store to {VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()
