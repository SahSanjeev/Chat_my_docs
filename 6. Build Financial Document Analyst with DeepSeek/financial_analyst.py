import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# Set page configuration
st.set_page_config(
    page_title="📊 Financial Document Analyst",
    page_icon="💹",
    layout="wide"
)

# Configuration
MODEL_NAME = "llama3.2:1b"  # Lightweight model for better performance
DOCS_DIR = r"C:\Users\THINK\Documents\Crewai\Examplecode\ollama-chatbot-main\3.chat_myPDF\rag-dataset\BOOKS"

# Initialize models with caching
@st.cache_resource
def load_models():
    return {
        'llm': ChatOllama(
            model=MODEL_NAME,
            base_url="http://localhost:11434",
            temperature=0.3  # More focused responses
        ),
        'embeddings': OllamaEmbeddings(model=MODEL_NAME)
    }

# Load and process financial documents
@st.cache_resource
def load_documents():
    if not os.path.exists(DOCS_DIR):
        st.error(f"Documents directory not found at: {DOCS_DIR}")
        return None
    
    try:
        loader = DirectoryLoader(
            DOCS_DIR, 
            glob="**/*.pdf", 
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        documents = loader.load()
        
        if not documents:
            st.warning(f"No PDF files found in: {DOCS_DIR}")
            return None
            
        # Split documents into chunks optimized for financial analysis
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Slightly larger chunks for financial context
            chunk_overlap=100,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        return chunks
    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")
        return None

# Create or load vector store
@st.cache_resource
def get_vector_store(_embeddings, chunks):
    if not chunks:
        return None
    return FAISS.from_documents(chunks, _embeddings)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

# UI Components
st.title("📊 Financial Document Analyst")
st.markdown("""
    <style>
    .stTextArea [data-baseweb="textarea"] {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and documents
with st.spinner("🔄 Initializing financial analysis system..."):
    models = load_models()
    chunks = load_documents()
    vector_store = get_vector_store(models['embeddings'], chunks) if chunks else None

# Sidebar for additional controls
with st.sidebar:
    st.header("Analysis Options")
    analysis_type = st.selectbox(
        "Analysis Type",
        ["General Analysis", "Financial Metrics", "Risk Assessment", "Competitive Analysis"]
    )
    show_context = st.checkbox("Show source context", value=True)

# Main chat interface
with st.container():
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("Ask About Financial Documents")
        user_input = st.text_area(
            "Enter your financial query:",
            placeholder="E.g., What are the key financial risks mentioned in the documents?",
            height=100
        )
        
        col1_1, col1_2 = st.columns(2)
        with col1_1:
            submit_btn = st.button("Analyze", type="primary")
        with col1_2:
            clear_btn = st.button("Clear Chat")

    with col2:
        st.subheader("Quick Analysis")
        if st.button("💰 Key Financial Metrics"):
            user_input = "Extract and summarize the key financial metrics from the documents."
        if st.button("📉 Risk Factors"):
            user_input = "List and explain the main risk factors mentioned in the documents."
        if st.button("📈 Growth Opportunities"):
            user_input = "What growth opportunities are mentioned in the documents?"

# Process user input
if clear_btn:
    st.session_state['chat_history'] = []
    st.rerun()

if submit_btn and user_input:
    with st.spinner("🔍 Analyzing financial documents..."):
        try:
            if vector_store is None:
                st.error("Cannot process request: No documents were loaded.")
            else:
                # Get relevant documents with higher weight to financial sections
                relevant_docs = vector_store.similarity_search(
                    f"{analysis_type}: {user_input}",
                    k=3
                )
                
                # Format context with document sources
                context = "\n\n".join([
                    f"Source {i+1}:\n{doc.page_content}" 
                    for i, doc in enumerate(relevant_docs)
                ])
                
                # Create financial analysis specific prompt
                prompt = f"""You are a financial analyst. {analysis_type} is requested.
                Provide a detailed analysis based on the following context from financial documents.
                Be precise with numbers and financial terms.
                
                Context:
                {context}
                
                Question: {user_input}
                
                Analysis:"""
                
                # Get response from the model
                response = models['llm'].invoke(prompt)
                
                # Update chat history
                st.session_state['chat_history'].append({
                    "user": user_input,
                    "assistant": response.content,
                    "context": context if show_context else None,
                    "analysis_type": analysis_type
                })
                
        except Exception as e:
            st.error(f"Error processing your request: {str(e)}")

# Display chat history with financial formatting
st.markdown("## 📜 Analysis History")
for i, chat in enumerate(reversed(st.session_state['chat_history'])):
    with st.expander(f"💼 {chat['analysis_type']}: {chat['user']}"):
        st.markdown(f"**📊 Analysis**:\n{chat['assistant']}")
        if chat['context'] and show_context:
            with st.expander("🔍 View Source Context"):
                st.text(chat['context'])
    st.markdown("---")