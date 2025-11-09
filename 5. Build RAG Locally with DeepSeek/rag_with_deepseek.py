import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# Set page configuration
st.set_page_config(page_title="📚 RAG with DeepSeek", layout="wide")

# Configuration
# Change this line:
# MODEL_NAME = "deepseek-coder:6.7b"

# To this:
MODEL_NAME = "llama3.2:1b"  # Much smaller model, should work with 8GB RAM
MODEL_NAME = "deepseek-coder:6.7b"
DOCS_DIR = r"C:\Users\THINK\Documents\Crewai\Examplecode\ollama-chatbot-main\3.chat_myPDF\rag-dataset\BOOKS"

# Initialize models
@st.cache_resource
def load_models():
    return {
        'llm': ChatOllama(model=MODEL_NAME, base_url="http://localhost:11434"),
        'embeddings': OllamaEmbeddings(model=MODEL_NAME)
    }

# Load and process documents
@st.cache_resource
def load_documents():
    if not os.path.exists(DOCS_DIR):
        st.error(f"Documents directory not found at: {DOCS_DIR}")
        return None
    
    try:
        # Load PDF documents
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
            
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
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

# UI
st.title("📚 RAG with DeepSeek")
st.write("Ask questions about your documents using DeepSeek's AI capabilities.")

# Load models and documents
with st.spinner("Initializing models and loading documents..."):
    models = load_models()
    chunks = load_documents()
    vector_store = get_vector_store(models['embeddings'], chunks) if chunks else None

# Chat interface
with st.form("chat_form"):
    user_input = st.text_area("Ask a question about the documents:", height=100)
    submit_button = st.form_submit_button("Ask")

# Process user input
if submit_button and user_input:
    with st.spinner("Processing your question..."):
        try:
            if vector_store is None:
                st.error("Cannot process request: No documents were loaded.")
            else:
                # Get relevant documents
                relevant_docs = vector_store.similarity_search(user_input, k=2)
                
                # Format context
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                
                # Create prompt with context
                prompt = f"""Answer the following question based on the provided context.
                If you don't know the answer, just say that you don't know, don't try to make up an answer.
                
                Context: {context}
                
                Question: {user_input}
                
                Answer:"""
                
                # Get response from the model
                response = models['llm'].invoke(prompt)
                
                # Update chat history
                st.session_state['chat_history'].append({
                    "user": user_input, 
                    "assistant": response.content,
                    "context": context
                })
                
        except Exception as e:
            st.error(f"Error processing your request: {str(e)}")

# Display chat history
st.write("## Chat History")
for i, chat in enumerate(reversed(st.session_state['chat_history'])):
    with st.expander(f"Q: {chat['user']}"):
        st.write(f"**You**: {chat['user']}")
        st.write(f"**Assistant**: {chat['assistant']}")
        with st.expander("View context used"):
            st.text(chat['context'])
    st.write("---")