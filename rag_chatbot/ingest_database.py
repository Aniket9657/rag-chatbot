import os
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma

# 1. Load PDF
loader = PyPDFLoader(r"D:\New_chatbot\rag_chatbot\data\knowledge.pdf")

docs = loader.load()

# 2. Split text into chunks
text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)

# 3. Use HuggingFace embeddings (free & offline)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. Create Chroma vector DB
vector_db = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="chroma_db"
)

print("✅ Vector DB created and persisted at 'chroma_db'")
