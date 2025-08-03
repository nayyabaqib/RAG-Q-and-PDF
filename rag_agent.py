import os
import time
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Langchain core classes and utilities
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Langchain LLM and chaining utilities
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever, create_retrieval_chain

# Text splitting and embeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Vector store
from langchain_chroma import Chroma

# PDF file loader
from langchain_community.document_loaders import PyPDFLoader

# Load environment variables
load_dotenv()

# Streamlit page setup
st.set_page_config(
    page_title="📄 RAG Q&A with PDF & Chat History",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📄 RAG Q&A with PDF uploads and chat history")

st.sidebar.header("🧭 Configuration")
st.sidebar.write(
    " - Enter your Groq API Key\n"
    " - Upload PDFs on the main page\n"
    " - Ask questions and see chat history"
)

# API Key Handling (sidebar first, then .env fallback)
input_api_key = st.sidebar.text_input("🔑 Groq API Key", type="password")
env_api_key = os.getenv("GROQ_API_KEY", "")
api_key = input_api_key if input_api_key else env_api_key

# HuggingFace token for embeddings (if needed)
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

# Validate API Key
if not api_key:
    st.warning("🚫 Groq API Key not found. Please enter it in the sidebar or set it in your .env file.")
    st.stop()

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Instantiate LLM
llm = ChatGroq(groq_api_key=api_key, model_name="gemma2-9b-it")

# PDF file uploader
uploaded_files = st.file_uploader(
    "📂 Choose PDF file(s)",
    type="pdf",
    accept_multiple_files=True
)

all_docs = []

if uploaded_files:
    with st.spinner("🔄 Loading and splitting PDFs..."):
        for pdf in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf.getvalue())
                pdf_path = tmp.name

            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            all_docs.extend(docs)

# Text splitting
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
splits = text_splitter.split_documents(all_docs)

st.write(f"✅ Loaded {len(all_docs)} documents, produced {len(splits)} chunks.")

if not splits:
    st.warning("⚠️ No text chunks found - please upload at least one valid PDF")
    st.stop()

# Vectorstore
@st.cache_resource(show_spinner=False)
def get_vectorstore(_splits):
    return Chroma.from_documents(
        _splits,
        embedding=embeddings,
        persist_directory="./chroma_index"
    )

vectorstore = get_vectorstore(splits)
retriever = vectorstore.as_retriever()

# Contextual retriever
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "Given the chat history and the latest user question, decide what to retrieve."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

history_aware_retriever = create_history_aware_retriever(
    llm,
    retriever,
    contextualize_q_prompt
)

# QA Chain
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant. Use the retrieved context to answer."
               " If you don't know, say so. Keep it under three sentences. \n\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# Session state and history storage
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

# Build RAG with message history
conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

# Streamlit UI
session_id = st.text_input("🆔 Session ID", value="default_session")
user_question = st.chat_input("✍🏻 Your question comes here...")

# Always fetch history first to avoid NameError
history = get_history(session_id)

if user_question:
    result = conversational_rag.invoke(
        {"input": user_question},
        config={"configurable": {"session_id": session_id}}
    )
    answer = result["answer"]

    st.chat_message("user").write(user_question)
    st.chat_message("assistant").write(answer)

# Chat History Viewer
with st.expander("🕘 Full Chat History"):
    for msg in history.messages:
        role = getattr(msg, "role", msg.type)
        content = msg.content
        st.write(f"**{role.capitalize()}**: {content}")

