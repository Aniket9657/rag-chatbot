import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import ChatPromptTemplate

# 1. Load environment variables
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

# 3. Initialize LLM (Groq Llama 3)
llm = ChatGroq(model="llama3-8b-8192", api_key=GROQ_API_KEY)
# 4. Build prompt for document QA
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the provided context to answer the question."),
    ("human", "Question: {input}\n\nContext: {context}")
])

# 5. Create chain
document_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, document_chain)

# 6. Chat loop
print("🤖 Chatbot is ready! Ask me anything (type 'exit' to quit).")
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    result = qa_chain.invoke({"input": query})
    print(f"Bot: {result['answer']}")
