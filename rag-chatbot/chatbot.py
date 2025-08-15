import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

# 1. Load environment variables from .env
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not found. Please add it to your .env file.")

# 2. Load vector database (Chroma)
vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)

retriever = vector_db.as_retriever()

# 3. Initialize LLM (Groq Llama 3 model)
llm = ChatGroq(model="llama3-8b-8192", api_key=GROQ_API_KEY)

# 4. Create Retrieval-QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# 5. Simple interactive chatbot loop
print("🤖 Chatbot is ready! Ask me anything (type 'exit' to quit).")
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    result = qa_chain({"query": query})
    print(f"Bot: {result['result']}")
