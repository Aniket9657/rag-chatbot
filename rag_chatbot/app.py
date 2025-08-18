import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Init FastAPI
app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input model
class Query(BaseModel):
    question: str

# Load DB + models
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_db = Chroma(
    persist_directory="backend/chroma_db",
    embedding_function=embeddings
)
retriever = vector_db.as_retriever()

# LLM
llm = ChatGroq(model="llama3-8b-8192", api_key=GROQ_API_KEY)

# ✅ Use LangChain RetrievalQA
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True  # keep docs if you want them
)

@app.post("/chat")
def chat(query: Query):
    result = qa_chain({"query": query.question})
    return {
        "answer": result["result"],  # LLM’s answer
        "sources": [doc.metadata.get("source", "Unknown") for doc in result["source_documents"]]
    }
