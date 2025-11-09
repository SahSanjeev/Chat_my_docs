import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Set page configuration - MUST be the first Streamlit command
st.set_page_config(page_title="📚 Chat with Books", layout="wide")

# Hardcoded path to books directory
books_dir = r"C:\Users\THINK\Documents\Crewai\Examplecode\ollama-chatbot-main\3.chat_myPDF\rag-dataset\BOOKS"
print(f"Using books directory: {books_dir}")  # Debug line

def load_and_process_docs():
    print(f"Looking for PDFs in: {books_dir}")  # Debug line
    if not os.path.exists(books_dir):
        st.error(f"Books directory not found at: {books_dir}")
        return None
    
    try:
        # Load PDF documents
        loader = DirectoryLoader(
            books_dir, 
            glob="**/*.pdf", 
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        documents = loader.load()
        
        if not documents:
            st.warning(f"No PDF files found in: {books_dir}")
            return None
            
        print(f"Loaded {len(documents)} documents")  # Debug line
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")  # Debug line
        
        # Create vector store
        embeddings = OllamaEmbeddings(model="llama3.2:1b")
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        return vector_store
    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

# Title and description
st.title("📚 Chat with Books")
st.write("Ask questions about the content of the PDF books in the collection.")

# Load documents
with st.spinner("Loading PDF books..."):
    vector_store = load_and_process_docs()

# Initialize chat model
model = ChatOllama(model="llama3.2:1b", base_url="http://localhost:11434/")

# Chat interface
with st.form("chat_form"):
    user_input = st.text_area("Ask a question about the books:", height=100)
    submit_button = st.form_submit_button("Send")

# Process user input
if submit_button and user_input:
    if vector_store is None:
        st.error("Cannot process request: No documents were loaded.")
    else:
        with st.spinner("Searching through the books..."):
            try:
                # Get relevant documents
                relevant_docs = vector_store.similarity_search(user_input, k=3)
                
                # Format context from relevant documents
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                
                # Create prompt with context
                prompt = f"""Answer the following question based on the provided context from books.
                If you don't know the answer, just say that you don't know, don't try to make up an answer.
                
                Context: {context}
                
                Question: {user_input}
                
                Answer:"""
                
                # Get response from the model
                response = model.invoke(prompt)
                
                # Update chat history
                st.session_state['chat_history'].append({"user": user_input, "assistant": response.content})
                
            except Exception as e:
                st.error(f"Error processing your request: {str(e)}")
                import traceback
                st.error(traceback.format_exc())

# Display chat history
st.write("## Chat History")
for chat in reversed(st.session_state['chat_history']):
    st.write(f"**🧑 You**: {chat['user']}")
    st.write(f"**📚 Assistant**: {chat['assistant']}")
    st.write("---")