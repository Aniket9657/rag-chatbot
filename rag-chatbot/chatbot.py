from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings


from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Load and split PDF
loader = PyPDFLoader("data/knowledge.pdf")
docs = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)

# Use HuggingFace embeddings (no OpenAI needed)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Store embeddings in Chroma DB
vector_db = Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")
retriever = vector_db.as_retriever(search_kwargs={"k": 5})

# Use Groq for LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model="mixtral-8x7b-32768",  # You can also use "llama3-70b-8192"
    temperature=0.5
)

# Chat function
def stream_response(message, history):
    docs = retriever.get_relevant_documents(message)
    knowledge = "\n\n".join(doc.page_content for doc in docs)
    prompt = f"""
    Use the following knowledge to answer:
    {knowledge}

    Question: {message}
    """
    response = llm.invoke(prompt)
    yield response.content

# Optional: if using Gradio UI
import gradio as gr
chatbot = gr.ChatInterface(stream_response)
chatbot.launch()
