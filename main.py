# ── MUST BE FIRST ──
from dotenv import load_dotenv
import os
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
import requests

# ── Hugging Face FAISS/PKL download setup ──
BASE_DIR = "symptom_checker_index"
FAISS_PATH = f"{BASE_DIR}/index.faiss"
PKL_PATH = f"{BASE_DIR}/index.pkl"

FAISS_URL = "https://huggingface.co/datasets/Jimmy90/pocket-doc-index/resolve/main/index.faiss"
PKL_URL = "https://huggingface.co/datasets/Jimmy90/pocket-doc-index/resolve/main/index.pkl"

def download_file(url, path):
    """Download a file from a URL if it doesn't exist locally."""
    if not os.path.exists(path):
        print(f"⬇️ Downloading {path}...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

# ── Global variable for the QA chain ──
qa_chain = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global qa_chain
    print("⏳ Loading RAG pipeline...")

    # ── Ensure OpenAI API key is available ──
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found!")

    # ── Step 1: Ensure FAISS files are present ──
    print("📦 Ensuring FAISS files exist...")
    download_file(FAISS_URL, FAISS_PATH)
    download_file(PKL_URL, PKL_PATH)

    # ── Step 2: Create embeddings ──
    embed = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        openai_api_key=api_key
    )

    # ── Step 3: Load FAISS index ──
    faiss_index = FAISS.load_local(
        BASE_DIR,
        embed,
        allow_dangerous_deserialization=True
    )

    # ── Step 4: Set up LLM and QA chain ──
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        openai_api_key=api_key
    )
    retriever = faiss_index.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    print("✅ RAG pipeline ready!")
    yield
    print("👋 Shutting down...")

# ── FastAPI app setup ──
app = FastAPI(title="Innov8 Hub Support API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic models ──
class Question(BaseModel):
    query: str

class Answer(BaseModel):
    answer: str
    status: str

# ── API routes ──
@app.post("/ask", response_model=Answer)
async def ask(question: Question):
    if not question.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        result = qa_chain.invoke({"query": question.query})
        return {"answer": result["result"], "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_loaded": qa_chain is not None}